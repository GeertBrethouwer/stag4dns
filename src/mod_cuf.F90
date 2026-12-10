!-----------------------------------------------------------------------
! CUDA Fortran test kernel (switch mom_cuf in &parallel, build with make ... CUF=1): convective term
! of the u-equation with shared-memory tiling, as an alternative to the OpenACC kernel of mod_rhs.
!
! A block of TX x TY threads (x, y), one point each, steps through kc consecutive z planes ("2.5D"
! tiling). Per plane k the block holds in shared memory
!   su: u of plane k,   i-3..i+3, j-3..j+3   (x and y stencils of u)
!   sv: v of plane k,   i-1..i+2, j-2..j+1   (v interpolated in x at the y-faces)
!   sw: w of plane k+1, i-1..i+2             (w interpolated in x at z-face k+1)
! and each thread keeps u(i,j,k-3..k+3) and the x-interpolated w at the z-faces k-2..k+1 in registers.
! Software pipelining: the global loads of plane k+1 (into registers q*) are issued before the
! computation of plane k and stored into shared memory at the start of the next plane, so that their
! latency overlaps the arithmetic. Each thread loads fixed tile entries (at most 4 of su and sv, 2 of
! sw) with indices computed once; global indices beyond the arrays are clamped (those entries are used
! only by threads outside the domain, whose results are not stored).
! The arithmetic is that of mom_u_c.inc (same order of operations).
! Result: ru(i,j,k) = cx+cy+cz for i = 1..nxl, j = 1..ny, k = 1..nzl.
!-----------------------------------------------------------------------
module mod_cuf
#ifdef _CUF
  use cudafor
  use mod_types, only: rp, ng, a1, a3, b1, b3
  implicit none
  private
  public :: conv_u_cuf
  ! tile: TX >= 6, TY >= 6 (the halo rows/columns of a tile are loaded by a second pass of the threads)
  integer, parameter :: TX = 32, TY = 16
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
    integer  :: ti, tj, i0, j0, i, j, ic, jc, k, ks, ke
    integer  :: ga1, ga2, gb1, gb2, gc1, gc2, gd1, gd2, ge
    logical  :: act, xu2, yu2, xv2, yv2
    real(rp) :: qu1, qu2, qu3, qu4, qv1, qv2, qv3, qv4, qw1, qw2, qn
    real(rp) :: um3, um2, um1, u0, up1, up2, up3, wm2, wm1, w0, wp1, hcj
    real(rp) :: fm3, fm1, fp1, fp3, cx, cy, cz
    !
    ti = threadIdx%x; tj = threadIdx%y
    i0 = (blockIdx%x-1)*TX; j0 = (blockIdx%y-1)*TY        ! the thread's point: i = i0+ti, j = j0+tj
    i = i0+ti; j = j0+tj
    ks = (blockIdx%z-1)*kc + 1; ke = min(ks+kc-1, nzl)
    act = (i <= nxl .and. j <= ny)
    ic = min(i, nxl); jc = min(j, ny)
    ! tile entries loaded by this thread: su (ti-3, tj-3) [+TX if xu2] x [+TY if yu2],
    ! sv (ti-1, tj-2) [+TX if xv2] x [+TY if yv2], sw (ti-1, tj) [+TX if xv2]
    xu2 = (ti-3+TX <= TX+3); yu2 = (tj-3+TY <= TY+3)
    xv2 = (ti-1+TX <= TX+2); yv2 = (tj-2+TY <= TY+1)
    ga1 = min(i0+ti-3, nxl+ng); ga2 = min(i0+ti-3+TX, nxl+ng)
    gb1 = min(j0+tj-3, jhi);    gb2 = min(j0+tj-3+TY, jhi)
    gc1 = min(i0+ti-1, nxl+ng); gc2 = min(i0+ti-1+TX, nxl+ng)
    gd1 = min(j0+tj-2, jhi);    gd2 = min(j0+tj-2+TY, jhi)
    ge  = min(j0+tj, jhi)
    qu2 = 0; qu3 = 0; qu4 = 0; qv2 = 0; qv3 = 0; qv4 = 0; qw2 = 0
    ! registers before plane ks: u(ks-3..ks+2), x-interpolated w at the z-faces ks-2..ks
    hcj = hc(jc)
    um3 = 0; wm2 = 0
    um2 = u(ic,jc,ks-3); um1 = u(ic,jc,ks-2); u0 = u(ic,jc,ks-1)
    up1 = u(ic,jc,ks);   up2 = u(ic,jc,ks+1); up3 = u(ic,jc,ks+2)
    wm1 = b1*(w(ic,jc,ks-2)+w(ic+1,jc,ks-2)) - b3*(w(ic-1,jc,ks-2)+w(ic+2,jc,ks-2))
    w0  = b1*(w(ic,jc,ks-1)+w(ic+1,jc,ks-1)) - b3*(w(ic-1,jc,ks-1)+w(ic+2,jc,ks-1))
    wp1 = b1*(w(ic,jc,ks  )+w(ic+1,jc,ks  )) - b3*(w(ic-1,jc,ks  )+w(ic+2,jc,ks  ))
    ! loads of plane ks
    qn = u(ic,jc,ks+3)
    qu1 = u(ga1,gb1,ks)
    if (xu2) qu2 = u(ga2,gb1,ks)
    if (yu2) qu3 = u(ga1,gb2,ks)
    if (xu2 .and. yu2) qu4 = u(ga2,gb2,ks)
    qv1 = v(gc1,gd1,ks)
    if (xv2) qv2 = v(gc2,gd1,ks)
    if (yv2) qv3 = v(gc1,gd2,ks)
    if (xv2 .and. yv2) qv4 = v(gc2,gd2,ks)
    qw1 = w(gc1,ge,ks+1)
    if (xv2) qw2 = w(gc2,ge,ks+1)
    !
    do k = ks, ke
      call syncthreads()      ! the previous plane is no longer read
      su(ti-3,tj-3) = qu1
      if (xu2) su(ti-3+TX,tj-3) = qu2
      if (yu2) su(ti-3,tj-3+TY) = qu3
      if (xu2 .and. yu2) su(ti-3+TX,tj-3+TY) = qu4
      sv(ti-1,tj-2) = qv1
      if (xv2) sv(ti-1+TX,tj-2) = qv2
      if (yv2) sv(ti-1,tj-2+TY) = qv3
      if (xv2 .and. yv2) sv(ti-1+TX,tj-2+TY) = qv4
      sw(ti-1,tj) = qw1
      if (xv2) sw(ti-1+TX,tj) = qw2
      um3 = um2; um2 = um1; um1 = u0; u0 = up1; up1 = up2; up2 = up3; up3 = qn
      call syncthreads()
      ! issue the loads of plane k+1 (used in the next pass)
      if (k < ke) then
        qn = u(ic,jc,k+4)
        qu1 = u(ga1,gb1,k+1)
        if (xu2) qu2 = u(ga2,gb1,k+1)
        if (yu2) qu3 = u(ga1,gb2,k+1)
        if (xu2 .and. yu2) qu4 = u(ga2,gb2,k+1)
        qv1 = v(gc1,gd1,k+1)
        if (xv2) qv2 = v(gc2,gd1,k+1)
        if (yv2) qv3 = v(gc1,gd2,k+1)
        if (xv2 .and. yv2) qv4 = v(gc2,gd2,k+1)
        qw1 = w(gc1,ge,k+2)
        if (xv2) qw2 = w(gc2,ge,k+2)
      end if
      ! computation of plane k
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
      if (act) ru(i,j,k) = cx+cy+cz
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
