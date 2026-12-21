use std::slice;

// Work on borrowed, dense row-major byte masks. The Python wrapper checks dimensions.
#[no_mangle]
pub unsafe extern "C" fn intersection(a:*const u8, b:*const u8, width:usize, height:usize, sa:usize, sb:usize)->usize{
    let mut total=0usize;
    for y in 0..height{
        let x=slice::from_raw_parts(a.add(y*sa),width);
        let z=slice::from_raw_parts(b.add(y*sb),width);
        // NumPy boolean masks use one 0/1 byte per pixel. Count eight or more pixels at a time.
        let blocks=width/8;
        let mut partial=0u32;
        for j in 0..blocks{
            let u=(x.as_ptr() as *const u64).add(j).read_unaligned();
            let v=(z.as_ptr() as *const u64).add(j).read_unaligned();
            partial+=(u & v).count_ones();
        }
        total+=partial as usize;
        for i in blocks*8..width {total+=((x[i]&z[i])!=0) as usize;}
    }
    total
}

#[no_mangle]
pub unsafe extern "C" fn shade(image:*mut u8,mask:*const u8,n:usize){
    let colors=[[0,0,0],[249,167,37],[247,78,51],[16,187,188]];
    let rgb=slice::from_raw_parts_mut(image,n*3);
    for (pixel, &k) in rgb.chunks_exact_mut(3).zip(slice::from_raw_parts(mask,n)){
        if k==0 || k>3 {continue;}
        for c in 0..3 {
            pixel[c]=((pixel[c] as u16*5+colors[k as usize][c]*3)/8) as u8;
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn jpeg(input:*const u8,len:usize,rgb:*mut u8,w:i32,h:i32)->bool{
    if w<1||h<1||w as i64*h as i64>24_000_000{return false;}
    let dec=tjInitDecompress();
    if dec.is_null(){return false;}
    let (mut a,mut b,mut sub,mut space)=(0,0,0,0);
    let ok=tjDecompressHeader3(dec,input,len,&mut a,&mut b,&mut sub,&mut space)==0
        && a==w && b==h && tjDecompress2(dec,input,len,rgb,w,0,h,0,4096)==0;
    tjDestroy(dec);
    ok
}
use std::ffi::c_void;
extern "C" {
    fn tjInitDecompress()->*mut c_void;
    fn tjDestroy(h:*mut c_void)->i32;
    fn tjDecompressHeader3(h:*mut c_void,data:*const u8,n:usize,w:*mut i32,height:*mut i32,sub:*mut i32,space:*mut i32)->i32;
    fn tjDecompress2(h:*mut c_void,data:*const u8,n:usize,out:*mut u8,w:i32,pitch:i32,height:i32,fmt:i32,flags:i32)->i32;
}