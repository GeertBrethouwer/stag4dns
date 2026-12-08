!-----------------------------------------------------------------------
! CUDA Fortran test kernel (switch mom_cuf in &parallel, build with make ... CUF=1): convective term
! of the u-equation with shared-memory tiling, as an alternative to the OpenACC kernel of mod_rhs.
!
! A block of TX x TY threads (x, y) steps through kc consecutive z planes ("2.5D" tiling). Per plane k
! the block loads into shared memory
!   su: u of plane k,   i-3..i+3, j-3..j+3   (x and y stencils of u)
!   sv: v of plane k,   i-1..i+2, j-2..j+1   (v interpolated in x at the y-faces)
!   sw: w of plane k+1, i-1..i+2             (w interpolated in x at z-face k+1)
! and each thread keeps u(i,j,k-3..k+3) and the x-interpolated w at the z-faces k-2..k+1 in registers,
! so that every value is read from global memory about once per block instead of once per stencil
! point. The arithmetic is that of mom_u_c.inc (results agree up to round-off: FMA contraction).
! Result: ru(i,j,k) = cx+cy+cz for i = 1..nxl, j = 1..ny, k = 1..nzl.
!-----------------------------------------------------------------------
module mod_cuf
#ifdef _CUF
  use cudafor
  use mod_types, only: rp, ng, a1, a3, b1, b3
  implicit none
  private
  public :: conv_u_cuf
  integer, parameter :: TX = 32, TY = 8
  logical :: launched = .false.
contains
  !
  attributes(global) subroutine conv_u_kernel(u, v, w, ru, hc, nxl, ny, nzl, jlo, jhi, kc, idx, idz)
    integer,  value :: nxl, ny, nzl, jlo, jhi, kc
    real(rp), value :: idx, idz
    real(rp), device, intent(in)    :: u(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    real(rp), device, intent(in)    :: v(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    real(rp), device, intent(in)    :: w(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    real(rp), device, intent(inout) :: ru(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    real(rp), device, intent(in)    :: hc(jlo:jhi)
    real(rp), shared :: su(-2:TX+3, -2:TY+3), sv(0:TX+2, -1:TY+1), sw(0:TX+2, 1:TY)
    integer  :: ti, tj, tid, i0, j0, i, j, k, ks, ke, e, li, lj, gi, gj
    logical  :: act
    real(rp) :: um3, um2, um1, u0, up1, up2, up3, wm2, wm1, w0, wp1, hcj
    real(rp) :: fm3, fm1, fp1, fp3, cx, cy, cz
    !
    ti = threadIdx%x; tj = threadIdx%y; tid = ti + TX*(tj-1)
    i0 = (blockIdx%x-1)*TX; j0 = (blockIdx%y-1)*TY        ! the thread's point: i = i0+ti, j = j0+tj
    i = i0+ti; j = j0+tj
    ks = (blockIdx%z-1)*kc + 1; ke = min(ks+kc-1, nzl)
    act = (i <= nxl .and. j <= ny)
    ! registers before plane ks: u(ks-3..ks+2), x-interpolated w at the z-faces ks-2..ks
    um2 = 0; um1 = 0; u0 = 0; up1 = 0; up2 = 0; up3 = 0; wm1 = 0; w0 = 0; wp1 = 0; hcj = 1
    um3 = 0; wm2 = 0
    if (act) then
      hcj = hc(j)
      um2 = u(i,j,ks-3); um1 = u(i,j,ks-2); u0 = u(i,j,ks-1)
      up1 = u(i,j,ks);   up2 = u(i,j,ks+1); up3 = u(i,j,ks+2)
      wm1 = b1*(w(i,j,ks-2)+w(i+1,j,ks-2)) - b3*(w(i-1,j,ks-2)+w(i+2,j,ks-2))
      w0  = b1*(w(i,j,ks-1)+w(i+1,j,ks-1)) - b3*(w(i-1,j,ks-1)+w(i+2,j,ks-1))
      wp1 = b1*(w(i,j,ks  )+w(i+1,j,ks  )) - b3*(w(i-1,j,ks  )+w(i+2,j,ks  ))
    end if
    !
    do k = ks, ke
      call syncthreads()      ! the previous plane is no longer read
      ! (local index li, lj <-> global i0+li, j0+lj; entries outside the arrays are used by inactive threads only)
      do e = tid-1, (TX+6)*(TY+6)-1, TX*TY
        li = mod(e, TX+6) - 2; lj = e/(TX+6) - 2; gi = i0+li; gj = j0+lj
        if (gi <= nxl+ng .and. gj <= jhi) then
          su(li,lj) = u(gi,gj,k)
        else
          su(li,lj) = 0
        end if
      end do
      do e = tid-1, (TX+3)*(TY+3)-1, TX*TY
        li = mod(e, TX+3); lj = e/(TX+3) - 1; gi = i0+li; gj = j0+lj
        if (gi <= nxl+ng .and. gj <= jhi) then
          sv(li,lj) = v(gi,gj,k)
        else
          sv(li,lj) = 0
        end if
      end do
      do e = tid-1, (TX+3)*TY-1, TX*TY
        li = mod(e, TX+3); lj = e/(TX+3) + 1; gi = i0+li; gj = j0+lj
        if (gi <= nxl+ng .and. gj <= jhi) then
          sw(li,lj) = w(gi,gj,k+1)
        else
          sw(li,lj) = 0
        end if
      end do
      call syncthreads()
      if (act) then
        um3 = um2; um2 = um1; um1 = u0; u0 = up1; up1 = up2; up2 = up3; up3 = u(i,j,k+3)
        wm2 = wm1; wm1 = w0; w0 = wp1
        wp1 = b1*(sw(ti,tj)+sw(ti+1,tj)) - b3*(sw(ti-1,tj)+sw(ti+2,tj))
        ! --- x
        fm3 = b1*(su(ti-2,tj)+su(ti-1,tj)) - b3*(su(ti-3,tj)+su(ti  ,tj))
        fm1 = b1*(su(ti-1,tj)+su(ti  ,tj)) - b3*(su(ti-2,tj)+su(ti+1,tj))
        fp1 = b1*(su(ti  ,tj)+su(ti+1,tj)) - b3*(su(ti-1,tj)+su(ti+2,tj))
        fp3 = b1*(su(ti+1,tj)+su(ti+2,tj)) - b3*(su(ti  ,tj)+su(ti+3,tj))
        cx = a1*(fp1*(u0+su(ti+1,tj)) - fm1*(su(ti-1,tj)+u0)) &
           - a3*(fp3*(u0+su(ti+3,tj)) - fm3*(su(ti-3,tj)+u0))
        cx = 0.5_rp*cx*idx
        ! --- y
        fm3 = b1*(sv(ti,tj-2)+sv(ti+1,tj-2)) - b3*(sv(ti-1,tj-2)+sv(ti+2,tj-2))
        fm1 = b1*(sv(ti,tj-1)+sv(ti+1,tj-1)) - b3*(sv(ti-1,tj-1)+sv(ti+2,tj-1))
        fp1 = b1*(sv(ti,tj  )+sv(ti+1,tj  )) - b3*(sv(ti-1,tj  )+sv(ti+2,tj  ))
        fp3 = b1*(sv(ti,tj+1)+sv(ti+1,tj+1)) - b3*(sv(ti-1,tj+1)+sv(ti+2,tj+1))
        cy = a1*(fp1*(u0+su(ti,tj+1)) - fm1*(su(ti,tj-1)+u0)) &
           - a3*(fp3*(u0+su(ti,tj+3)) - fm3*(su(ti,tj-3)+u0))
        cy = 0.5_rp*cy/hcj
        ! --- z
        cz = a1*(w0*(u0+up1) - wm1*(um1+u0)) - a3*(wp1*(u0+up3) - wm2*(um3+u0))
        cz = 0.5_rp*cz*idz
        ru(i,j,k) = cx+cy+cz
      end if
    end do
  end subroutine conv_u_kernel
  !
  ! launch on the stream of the synchronous OpenACC constructs (ordered with the OpenACC kernels);
  ! called inside !$acc host_data use_device(u, v, w, ru, hc)
  subroutine conv_u_cuf(u, v, w, ru, hc, nxl, ny, nzl, jlo, jhi, kchunk, idx, idz)
    use openacc, only: acc_get_cuda_stream, acc_async_sync
    integer,  intent(in) :: nxl, ny, nzl, jlo, jhi, kchunk
    real(rp), intent(in) :: idx, idz
    real(rp), device :: u(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng), v(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    real(rp), device :: w(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng), ru(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    real(rp), device :: hc(jlo:jhi)
    integer(kind=cuda_stream_kind) :: st
    type(dim3) :: grid, tblock
    integer :: kc, ierr
    kc = kchunk; if (kc <= 1) kc = 16
    st = acc_get_cuda_stream(acc_async_sync)
    tblock = dim3(TX, TY, 1)
    grid = dim3((nxl+TX-1)/TX, (ny+TY-1)/TY, (nzl+kc-1)/kc)
    call conv_u_kernel<<<grid, tblock, 0, st>>>(u, v, w, ru, hc, nxl, ny, nzl, jlo, jhi, kc, idx, idz)
    if (.not. launched) then
      launched = .true.
      ierr = cudaGetLastError()
      if (ierr /= cudaSuccess) write(*,'(2a)') 'conv_u_cuf: launch failed: ', trim(cudaGetErrorString(ierr))
    end if
  end subroutine conv_u_cuf
#endif
end module mod_cuf
