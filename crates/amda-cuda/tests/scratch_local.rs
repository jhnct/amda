//! Scratch memory check: a 1 KiB `.local` array with a dynamic index, so tier 1 keeps it in
//! private memory (`scratch_*` instructions on GFX11+). Run with `AMDA_TIER=1`.
use amda_compiler::fatbin::FATBIN_WRAPPER_MAGIC;
use amda_cuda::{
    __cudaPopCallConfiguration, __cudaPushCallConfiguration, __cudaRegisterFatBinary,
    __cudaRegisterFatBinaryEnd, __cudaRegisterFunction, __cudaUnregisterFatBinary,
    cudaDeviceSynchronize, cudaFree, cudaLaunchKernel, cudaMalloc, cudaMemcpy, cudaSetDevice,
    CudaErrorT, CudaMemcpyKind, CudaStreamT, Dim3, FatBinCWrapper,
};
use core::ffi::c_void;
use std::ffi::CString;

const SCRATCH_DYN_PTX: &str = r#"
.version 7.8
.target sm_80
.address_size 64

.visible .entry scratch_dyn(
    .param .u64 in_ptr,
    .param .u64 out_ptr,
    .param .u32 k
)
{
    .local .align 4 .b8 arr[1024];
    .reg .pred %p<2>;
    .reg .b32 %r<10>;
    .reg .b64 %rd<12>;

    mov.u32 %r0, %tid.x;
    ld.param.u64 %rd8, [in_ptr];
    cvta.to.global.u64 %rd8, %rd8;
    mov.u64 %rd0, arr;
    mov.u32 %r2, 0;
LOOP:
    mul.wide.u32 %rd1, %r2, 4;
    add.u64 %rd9, %rd8, %rd1;
    ld.global.u32 %r7, [%rd9];
    add.u32 %r3, %r7, %r0;
    add.u64 %rd2, %rd0, %rd1;
    st.local.u32 [%rd2], %r3;
    add.u32 %r2, %r2, 1;
    setp.lt.u32 %p0, %r2, 256;
    @%p0 bra LOOP;
    ld.param.u32 %r4, [k];
    mul.lo.u32 %r5, %r0, 7;
    add.u32 %r5, %r5, %r4;
    and.b32 %r5, %r5, 255;
    mul.wide.u32 %rd3, %r5, 4;
    add.u64 %rd4, %rd0, %rd3;
    ld.local.u32 %r6, [%rd4];
    ld.param.u64 %rd5, [out_ptr];
    cvta.to.global.u64 %rd5, %rd5;
    mul.wide.u32 %rd6, %r0, 4;
    add.u64 %rd7, %rd5, %rd6;
    st.global.u32 [%rd7], %r6;
    ret;
}
"#;

#[test]
fn scratch_local_array_dynamic_index() {
    assert_eq!(cudaSetDevice(0), CudaErrorT::CudaSuccess);
    let h_in: Vec<u32> = (0..256u32).map(|i| i * 3 + 1).collect();
    let k = 5u32;
    let mut d_in: *mut c_void = core::ptr::null_mut();
    let mut d_out: *mut c_void = core::ptr::null_mut();
    assert_eq!(cudaMalloc(&mut d_in, 1024), CudaErrorT::CudaSuccess);
    assert_eq!(cudaMalloc(&mut d_out, 64 * 4), CudaErrorT::CudaSuccess);
    assert_eq!(
        cudaMemcpy(
            d_in,
            h_in.as_ptr() as *const c_void,
            1024,
            CudaMemcpyKind::HostToDevice
        ),
        CudaErrorT::CudaSuccess
    );

    let mut arg_in = d_in as u64;
    let mut arg_out = d_out as u64;
    let mut arg_k = k;
    let mut params = [
        (&mut arg_in as *mut u64) as *mut c_void,
        (&mut arg_out as *mut u64) as *mut c_void,
        (&mut arg_k as *mut u32) as *mut c_void,
    ];
    launch_ptx_kernel(
        SCRATCH_DYN_PTX,
        "scratch_dyn",
        Dim3 { x: 1, y: 1, z: 1 },
        Dim3 { x: 64, y: 1, z: 1 },
        0,
        &mut params,
    );

    let mut h_out = [0u32; 64];
    assert_eq!(
        cudaMemcpy(
            h_out.as_mut_ptr() as *mut c_void,
            d_out,
            64 * 4,
            CudaMemcpyKind::DeviceToHost
        ),
        CudaErrorT::CudaSuccess
    );
    for (t, &got) in h_out.iter().enumerate() {
        let t = t as u32;
        assert_eq!(got, h_in[((t * 7 + k) & 255) as usize] + t, "thread {t}");
    }
    assert_eq!(cudaFree(d_in), CudaErrorT::CudaSuccess);
    assert_eq!(cudaFree(d_out), CudaErrorT::CudaSuccess);
}

fn launch_ptx_kernel(
    ptx: &str,
    kernel_name: &str,
    grid: Dim3,
    block: Dim3,
    shared_mem: usize,
    args: &mut [*mut c_void],
) {
    let mut ptx_bytes = ptx.as_bytes().to_vec();
    ptx_bytes.push(0);
    let wrapper = FatBinCWrapper {
        magic: FATBIN_WRAPPER_MAGIC,
        version: 1,
        data: ptx_bytes.as_ptr() as *const c_void,
        filename_or_fatbins: core::ptr::null(),
    };
    let handle = __cudaRegisterFatBinary((&wrapper as *const FatBinCWrapper) as *mut c_void);
    assert!(!handle.is_null(), "fatbin registration must succeed");

    let host_fn = Box::into_raw(Box::new(0u8)) as *const core::ffi::c_char;
    let c_name = CString::new(kernel_name).expect("valid CString");
    __cudaRegisterFunction(
        handle,
        host_fn,
        c_name.as_ptr() as *mut core::ffi::c_char,
        c_name.as_ptr(),
        -1,
        core::ptr::null_mut(),
        core::ptr::null_mut(),
        core::ptr::null_mut(),
        core::ptr::null_mut(),
        core::ptr::null_mut(),
    );
    __cudaRegisterFatBinaryEnd(handle);

    assert_eq!(
        __cudaPushCallConfiguration(grid, block, shared_mem, core::ptr::null_mut()),
        0
    );
    let mut popped_grid = Dim3 { x: 0, y: 0, z: 0 };
    let mut popped_block = Dim3 { x: 0, y: 0, z: 0 };
    let mut popped_shared = 0usize;
    let mut popped_stream: CudaStreamT = core::ptr::null_mut();
    assert_eq!(
        __cudaPopCallConfiguration(
            &mut popped_grid,
            &mut popped_block,
            &mut popped_shared,
            &mut popped_stream
        ),
        CudaErrorT::CudaSuccess
    );
    assert_eq!(
        cudaLaunchKernel(
            host_fn as *const c_void,
            popped_grid,
            popped_block,
            args.as_mut_ptr(),
            popped_shared,
            popped_stream,
        ),
        CudaErrorT::CudaSuccess
    );
    assert_eq!(cudaDeviceSynchronize(), CudaErrorT::CudaSuccess);

    __cudaUnregisterFatBinary(handle);
    unsafe {
        drop(Box::from_raw(host_fn as *mut u8));
    }
}
