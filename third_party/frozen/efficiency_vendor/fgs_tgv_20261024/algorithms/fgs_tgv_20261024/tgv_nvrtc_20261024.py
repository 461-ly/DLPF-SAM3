"""Independent fused execution of the frozen full-C TGV2 Torch equations.

No training or model. NVRTC/CUDA driver comes from installed Torch/Windows.
Preserves the full C joint projections and all 500 source iterations. Floating
point reduction order differs (serial C reduction), so no bit-exact claim.
Original equation-port source license/provenance remains tgv_second_order.py.
"""
import ctypes as ct
import hashlib
import os
from pathlib import Path
import time
import torch
import tgv_second_order as reference

SOURCE_SHA = "dbec1633cb12cd6f16fcf8a6a246d99bacb2d82159a2c73f47bd68890c0b0961"
RULE = dict(reference.RULE)
_CACHE = {}
CUDA = r'''
extern "C" __global__ void dual(
 const float* ub,const float* bx,const float* by,
 float* px,float* py,float* qxx,float* qyy,float* qxy,
 int C,int H,int W,float td){
 int j=blockIdx.x*blockDim.x+threadIdx.x,N=H*W;
 if(j>=N)return;
 int r=j/W,c=j-r*W;
 float sp=0.f,sq=0.f;
 for(int a=0;a<C;a++){
  int i=a*N+j;
  float gx=r<H-1?ub[i+W]-ub[i]:0.f;
  float gy=c<W-1?ub[i+1]-ub[i]:0.f;
  float ex=r<H-1?bx[i+W]-bx[i]:0.f;
  float ey=c<W-1?by[i+1]-by[i]:0.f;
  float exy=.5f*((c<W-1?bx[i+1]-bx[i]:0.f)+(r<H-1?by[i+W]-by[i]:0.f));
  float p=px[i]+td*(gx-bx[i]),t=py[i]+td*(gy-by[i]);
  float x=qxx[i]+td*ex,y=qyy[i]+td*ey,z=qxy[i]+td*exy;
  sp=sp+(p*p+t*t); sq=sq+((x*x+y*y)+2.f*(z*z));
 }
 float fp=1.f/fmaxf(1.f,sqrtf(sp)*10.f);
 float fq=1.f/fmaxf(1.f,sqrtf(sq)*5.f);
 for(int a=0;a<C;a++){
  int i=a*N+j;
  float gx=r<H-1?ub[i+W]-ub[i]:0.f;
  float gy=c<W-1?ub[i+1]-ub[i]:0.f;
  float ex=r<H-1?bx[i+W]-bx[i]:0.f;
  float ey=c<W-1?by[i+1]-by[i]:0.f;
  float exy=.5f*((c<W-1?bx[i+1]-bx[i]:0.f)+(r<H-1?by[i+W]-by[i]:0.f));
  px[i]=(px[i]+td*(gx-bx[i]))*fp;
  py[i]=(py[i]+td*(gy-by[i]))*fp;
  qxx[i]=(qxx[i]+td*ex)*fq;
  qyy[i]=(qyy[i]+td*ey)*fq;
  qxy[i]=(qxy[i]+td*exy)*fq;
 }
}
__device__ float divg(const float*x,const float*y,int i,int r,int c,int H,int W){
 float d=0.f;
 if(r<H-1)d=d+x[i]; if(r>0)d=d-x[i-W];
 if(c<W-1)d=d+y[i]; if(c>0)d=d-y[i-1];
 return d;
}
extern "C" __global__ void primal(
 const float*f,float*u,float*ub,float*wx,float*wy,float*bx,float*by,
 const float*px,const float*py,const float*qxx,const float*qyy,const float*qxy,
 float*du,float*dw,int C,int H,int W,float tp,float inv,int last){
 int i=blockIdx.x*blockDim.x+threadIdx.x,N=H*W;
 if(i>=C*N)return;
 int j=i%N,r=j/W,c=j-r*W;
 float v=f[i]+divg(px,py,i,r,c,H,W);
 float old=u[i],ox=wx[i],oy=wy[i];
 float un=v+(old-v)*inv;
 float xn=ox+tp*(px[i]+divg(qxx,qxy,i,r,c,H,W));
 float yn=oy+tp*(py[i]+divg(qxy,qyy,i,r,c,H,W));
 ub[i]=2.f*un-old; bx[i]=2.f*xn-ox; by[i]=2.f*yn-oy;
 u[i]=un;wx[i]=xn;wy[i]=yn;
 if(last){du[i]=fabsf(un-old);dw[i]=fmaxf(fabsf(xn-ox),fabsf(yn-oy));}
}
'''


def _check(code, where):
    if code: raise RuntimeError(f"TGV_NVRTC_{where}_ERROR_{code}")


def _kernels(device):
    key = int(device.index if device.index is not None else torch.cuda.current_device())
    if key in _CACHE: return _CACHE[key]
    path = Path(reference.__file__)
    if hashlib.sha256(path.read_bytes()).hexdigest() != SOURCE_SHA:
        raise ValueError("TGV_FROZEN_REFERENCE_SOURCE_CHANGED")
    lib = Path(torch.__file__).parent / "lib"
    if os.name != 'nt': raise RuntimeError("THIS_MINIMAL_LOADER_IS_WINDOWS_ONLY")
    directory = os.add_dll_directory(str(lib))
    rtc = ct.CDLL(str(lib / 'nvrtc64_120_0.dll'))
    rtc.nvrtcCreateProgram.argtypes=[ct.POINTER(ct.c_void_p),ct.c_char_p,ct.c_char_p,ct.c_int,ct.c_void_p,ct.c_void_p]
    rtc.nvrtcCompileProgram.argtypes=[ct.c_void_p,ct.c_int,ct.POINTER(ct.c_char_p)]
    rtc.nvrtcGetProgramLogSize.argtypes=[ct.c_void_p,ct.POINTER(ct.c_size_t)]
    rtc.nvrtcGetProgramLog.argtypes=[ct.c_void_p,ct.c_void_p]
    rtc.nvrtcGetPTXSize.argtypes=[ct.c_void_p,ct.POINTER(ct.c_size_t)]
    rtc.nvrtcGetPTX.argtypes=[ct.c_void_p,ct.c_void_p]
    rtc.nvrtcDestroyProgram.argtypes=[ct.POINTER(ct.c_void_p)]
    prog=ct.c_void_p()
    _check(rtc.nvrtcCreateProgram(ct.byref(prog),CUDA.encode(),b'tgv_fused.cu',0,None,None),'CREATE')
    arch=torch.cuda.get_device_capability(key)
    opts=[f'--gpu-architecture=compute_{arch[0]}{arch[1]}'.encode(),b'--std=c++11',b'--fmad=false']
    options=(ct.c_char_p*len(opts))(*opts)
    result=rtc.nvrtcCompileProgram(prog,len(opts),options)
    log_size=ct.c_size_t();rtc.nvrtcGetProgramLogSize(prog,ct.byref(log_size))
    log=ct.create_string_buffer(log_size.value);rtc.nvrtcGetProgramLog(prog,log)
    if result: raise RuntimeError(f'TGV_NVRTC_COMPILE_{result}: {log.value.decode()}')
    size=ct.c_size_t();_check(rtc.nvrtcGetPTXSize(prog,ct.byref(size)),'PTXSIZE')
    ptx=ct.create_string_buffer(size.value);_check(rtc.nvrtcGetPTX(prog,ptx),'PTX')
    rtc.nvrtcDestroyProgram(ct.byref(prog))
    drv=ct.WinDLL('nvcuda.dll')
    drv.cuModuleLoadData.argtypes=[ct.POINTER(ct.c_void_p),ct.c_void_p]
    drv.cuModuleGetFunction.argtypes=[ct.POINTER(ct.c_void_p),ct.c_void_p,ct.c_char_p]
    drv.cuLaunchKernel.argtypes=[ct.c_void_p,*([ct.c_uint]*7),ct.c_void_p,ct.POINTER(ct.c_void_p),ct.c_void_p]
    module=ct.c_void_p();_check(drv.cuModuleLoadData(ct.byref(module),ptx),'MODULE')
    functions=[]
    for name in (b'dual',b'primal'):
        fun=ct.c_void_p();_check(drv.cuModuleGetFunction(ct.byref(fun),module,name),'FUNCTION');functions.append(fun)
    data=(drv,module,functions,directory,rtc,dict(compile_options=[o.decode() for o in opts],compile_log=log.value.decode(),gpu_arch=list(arch)))
    _CACHE[key]=data
    return data


def _launch(driver,function,n,stream,args):
    packed=(ct.c_void_p*len(args))(*(ct.addressof(a) for a in args))
    _check(driver.cuLaunchKernel(function,(n+127)//128,1,1,128,1,1,0,ct.c_void_p(stream),packed,None),'LAUNCH')


@torch.no_grad()
def denoise(source,enabled=True,cost_limit_seconds=60.):
    if not isinstance(source,torch.Tensor) or source.ndim!=3 or source.dtype!=torch.float32 or min(source.shape)<1:
        raise ValueError('TGV_REQUIRES_NONEMPTY_FLOAT32_CHW')
    if not bool(torch.isfinite(source).all()) or float(source.amin())<0 or float(source.amax())>1:
        raise ValueError('TGV_SOURCE_REQUIRES_FINITE_UNNORMALIZED_0_1')
    if not isinstance(enabled,bool): raise ValueError('TGV_ENABLED_MUST_BE_BOOL')
    if not enabled:
        return source.clone(),dict(enabled=False,disabled_exact=True,iterations=0,GT_read=False,neural_forwards=0)
    if source.device.type!='cuda': raise ValueError('TGV_NVRTC_REQUIRES_CUDA')
    if not source.is_contiguous(): raise ValueError('TGV_NVRTC_REQUIRES_CONTIGUOUS_CHW')
    with torch.cuda.device(source.device),torch.autocast('cuda',enabled=False):
        loaded=_kernels(source.device);driver,module,functions,_,_,compiler=loaded
        torch.cuda.synchronize();started=time.perf_counter();torch.cuda.reset_peak_memory_stats()
        u=source.clone();ub=source.clone()
        wx,wy,bx,by,px,py,qxx,qyy,qxy,du,dw=[torch.zeros_like(source) for _ in range(11)]
        C,H,W=source.shape;N=H*W
        pointer=lambda t:ct.c_void_p(t.data_ptr())
        dims=[ct.c_int(C),ct.c_int(H),ct.c_int(W)]
        da=[pointer(t) for t in (ub,bx,by,px,py,qxx,qyy,qxy)]+dims+[ct.c_float(0.)]
        pa=[pointer(t) for t in (source,u,ub,wx,wy,bx,by,px,py,qxx,qyy,qxy,du,dw)]+dims+[ct.c_float(0.),ct.c_float(0.),ct.c_int(0)]
        stream=torch.cuda.current_stream().cuda_stream
        for k in range(reference.RULE['maxiter']):
            tp=1./(k+1);da[-1].value=(k+1)/12.
            pa[-3].value=tp;pa[-2].value=1./(1.+tp);pa[-1].value=int(k==reference.RULE['maxiter']-1)
            _launch(driver,functions[0],N,stream,da);_launch(driver,functions[1],C*N,stream,pa)
            if k%25==24:
                torch.cuda.synchronize()
                if time.perf_counter()-started>cost_limit_seconds:
                    raise TimeoutError('TGV_NVRTC_WHOLE_IMAGE_COST_GUARD')
        torch.cuda.synchronize();iteration_seconds=time.perf_counter()-started
        info=reference._diagnostics(source,u,(wx,wy,px,py,qxx,qyy,qxy),reference.RULE['maxiter'],du.amax(),dw.amax())
        torch.cuda.synchronize()
        info.update(enabled=True,actual_seconds=time.perf_counter()-started,iteration_seconds=iteration_seconds,
                    peak_allocated_bytes=int(torch.cuda.max_memory_allocated()),compiler=compiler,
                    runtime='installed Torch NVRTC DLL + Windows CUDA driver',backend='two custom CUDA FP32 kernels per iteration',
                    full_channel_count=C,
                    reference_source_sha256=SOURCE_SHA,kernels_per_iteration=2,full_C_joint_projection=True,
                    numerical_difference='FP32 serial class reduction and fused stencils; no bit-exact claim',
                    GT_read=False,neural_forwards=0)
        return u,info
