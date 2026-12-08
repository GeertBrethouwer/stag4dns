!-----------------------------------------------------------------------
! stag4dns -- direct pressure Poisson solver
!
!   (Dx Gx + Dz Gz + Dy Gy) p = rhs
!
! x, z : FFTs (half-complex in the pencil path, complex in the slab path); the 4th-order staggered Laplacian has the
!        modified wavenumber  lam(th) = -[ (9/4)sin(th/2) - (1/12)sin(3th/2) ]^2/d^2
! y    : for every (kx,kz) a real banded system (Lyp + lam I) p = rhs with
!        half-bandwidth <= 4, solved by on-the-fly Gaussian elimination
!        (one GPU thread per wavenumber pair, coalesced along i).
!        The (0,0) mode is singular (pressure defined up to a constant):
!        its last equation is replaced by p(ny) = 0.
!
! Two data paths:
!   slab (p1 = 1, the usual GPU set-up): complex x-FFT (D2Z) directly in the y-pencil,
!        ONE all-to-all of the complex x-modes to the s-pencil (nz, nxs, ny) that holds
!        all of z and y, complex z-FFT (Z2Z), banded y-solve on the complex (kx, kz) modes
!        and inverse z-FFT there, one all-to-all back, inverse x-FFT (Z2D).
!        2 all-to-alls per solve, no conversion kernels.
!   pencil (otherwise): y->x, x-FFT, x->y, y->z, z-FFT, z->y, y-solve and back.
!        8 transposes per solve, 4 of them inside comm_z and 4 inside comm_x.
!-----------------------------------------------------------------------
module mod_poisson
  use mod_types
  use mod_decomp
  use mod_fft
  use mod_grid, only: lyp, dx, dz
  use mod_timer
  implicit none
  private
  public :: poisson_init, poisson_finalize, poisson_solve, band_wk, filter_xz
  real(rp), allocatable :: px(:,:,:), pz(:,:,:), lamx(:), lamz(:)
  ! workspace of the banded y-solvers (U factor), shared by the Poisson and
  ! implicit-viscous solvers (never active at the same time)
  real(rp), allocatable :: band_wk(:,:,:,:)
contains
  !
  subroutine poisson_init()
    integer :: m, kk
    real(rp) :: th
    allocate(px(nx,nyx,nzl), pz(nz,nxl,nyz), band_wk(nxl,nbmax,ny,nzl), lamx(nx), lamz(nz))
    px = 0; pz = 0; band_wk = 0
    do m = 0, nx-1
      kk = min(m, nx-m); th = 2*pi*kk/nx
      lamx(m+1) = -((9._rp/4)*sin(th/2) - (1._rp/12)*sin(1.5_rp*th))**2/dx**2
    end do
    do m = 0, nz-1
      kk = min(m, nz-m); th = 2*pi*kk/nz
      lamz(m+1) = -((9._rp/4)*sin(th/2) - (1._rp/12)*sin(1.5_rp*th))**2/dz**2
    end do
    !$acc enter data copyin(px, pz, band_wk, lamx, lamz)
    call fft_init(px, pz)
    ! one solve (of zeros) before the time steps: CUDA loads the kernels of the slab path (FFTs,
    ! pipelined transposes) at their first launch (~40 ms), which otherwise falls into the first step
    if (slab) call poisson_solve(px)
    if (myid == 0) then
      if (slab) then
        write(*,'(a)') '  Poisson solver: slab (x-FFT in the y-pencil, 2 all-to-alls per solve)'
      else
        write(*,'(a)') '  Poisson solver: pencil (8 transposes per solve)'
      end if
    end if
  end subroutine poisson_init
  !
  subroutine poisson_finalize()
    call fft_finalize()
    !$acc exit data delete(px, pz, band_wk, lamx, lamz)
    deallocate(px, pz, band_wk, lamx, lamz)
  end subroutine poisson_finalize
  !
  ! in: rhs in a y-pencil array (no halos); out: solution (same array)
  subroutine poisson_solve(py)
    real(rp), intent(inout) :: py(nxl, ny, nzl)
    if (slab) then
      ! p1 = 1: py is (nx, ny, nzl), the shape of the x-pencil
      call tic('poisson:fft_x');     call fft_x_fwd_c(py);            call toc('poisson:fft_x')
      call tic('poisson:transpose'); call transpose_y_to_s(cxb, czs); call toc('poisson:transpose')
      call tic('poisson:fft_z');     call fft_s_fwd();                call toc('poisson:fft_z')
      call tic('poisson:band_solve');call band_solve_s(czs, band_wk, nz*nxs); call toc('poisson:band_solve')
      call tic('poisson:fft_z');     call fft_s_bwd();                call toc('poisson:fft_z')
      call tic('poisson:transpose'); call transpose_s_to_y(czs, cxb); call toc('poisson:transpose')
      call tic('poisson:fft_x');     call fft_x_bwd_c(py);            call toc('poisson:fft_x')
      return
    end if
    call tic('poisson:transpose'); call transpose_y_to_x(py, px); call toc('poisson:transpose')
    call tic('poisson:fft_x');     call fft_x_fwd(px);            call toc('poisson:fft_x')
    call tic('poisson:transpose'); call transpose_x_to_y(px, py)
                                   call transpose_y_to_z(py, pz); call toc('poisson:transpose')
    call tic('poisson:fft_z');     call fft_z_fwd(pz);            call toc('poisson:fft_z')
    call tic('poisson:transpose'); call transpose_z_to_y(pz, py); call toc('poisson:transpose')
    call tic('poisson:band_solve');call band_solve(py);           call toc('poisson:band_solve')
    call tic('poisson:transpose'); call transpose_y_to_z(py, pz); call toc('poisson:transpose')
    call tic('poisson:fft_z');     call fft_z_bwd(pz);            call toc('poisson:fft_z')
    call tic('poisson:transpose'); call transpose_z_to_y(pz, py)
                                   call transpose_y_to_x(py, px); call toc('poisson:transpose')
    call tic('poisson:fft_x');     call fft_x_bwd(px);            call toc('poisson:fft_x')
    call tic('poisson:transpose'); call transpose_x_to_y(px, py); call toc('poisson:transpose')
  end subroutine poisson_solve
  !
  ! spectral filter in x and z of a y-pencil field (used for initial disturbances):
  !   kind 1 ('noise'): keep 0 < |mx| <= ax or 0 < |mz| <= az (all |mx| <= ax, |mz| <= az, not (0,0))
  !   kind 2 ('large'): keep (mx = 0 or n1 <= mx <= ax) and (mz = 0 or n1 <= |mz| <= az), not (0,0)
  ! (mx, mz: integer wavenumbers; the mean (0,0) is always removed)
  subroutine filter_xz(py, kind, ax, az, n1)
    real(rp), intent(inout) :: py(nxl, ny, nzl)
    integer, intent(in) :: kind, ax, az, n1
    integer :: i, j, k, mx, mz, io, ko, nxl_, nzl_, ny_, nx_, nz_
    real(rp) :: norm
    logical :: keep, inx, inz
    nxl_ = nxl; nzl_ = nzl; ny_ = ny; nx_ = nx; nz_ = nz; io = ioff; ko = koff
    norm = 1._rp/(real(nx,rp)*real(nz,rp))
    call transpose_y_to_x(py, px); call fft_x_fwd(px); call transpose_x_to_y(px, py)
    call transpose_y_to_z(py, pz); call fft_z_fwd(pz); call transpose_z_to_y(pz, py)
    !$acc parallel loop collapse(3) default(present) private(keep, inx, inz)
    do k = 1, nzl_
      do j = 1, ny_
        do i = 1, nxl_
          mx = min(io+i-1, nx_-(io+i-1)); mz = min(ko+k-1, nz_-(ko+k-1))
          if (kind == 1) then
            keep = (mx <= ax .and. mz <= az)
          else
            inx = (mx == 0) .or. (mx >= n1 .and. mx <= ax)
            inz = (mz == 0) .or. (mz >= n1 .and. mz <= az)
            keep = inx .and. inz
          end if
          if (mx == 0 .and. mz == 0) keep = .false.
          if (keep) then
            py(i,j,k) = py(i,j,k)*norm
          else
            py(i,j,k) = 0._rp
          end if
        end do
      end do
    end do
    call transpose_y_to_z(py, pz); call fft_z_bwd(pz); call transpose_z_to_y(pz, py)
    call transpose_y_to_x(py, px); call fft_x_bwd(px); call transpose_x_to_y(px, py)
  end subroutine filter_xz
  !
  subroutine band_solve(ph)
    real(rp), intent(inout) :: ph(nxl, ny, nzl)
    real(rp) :: r(-nbmax:nbmax), lam, b, f, d, s, norm
    integer  :: i, j, k, m, n, c, nxl_, nzl_, ny_, io, ko
    logical  :: zmode
    nxl_ = nxl; nzl_ = nzl; ny_ = ny; io = ioff; ko = koff
    norm = 1._rp/(real(nx,rp)*real(nz,rp))
    !$acc parallel loop gang vector collapse(2) default(present) private(r)
    do k = 1, nzl_
      do i = 1, nxl_
        lam   = lamx(io+i) + lamz(ko+k)
        zmode = (io+i == 1 .and. ko+k == 1)
        ! forward elimination (unit-diagonal U stored in band_wk, rhs overwritten by y)
        !$acc loop seq
        do j = 1, ny_
          !$acc loop seq
          do m = -nbmax, nbmax
            r(m) = lyp(m,j)
          end do
          r(0) = r(0) + lam
          b = ph(i,j,k)*norm
          if (zmode .and. j == ny_) then
            r(:) = 0._rp; r(0) = 1._rp; b = 0._rp
          end if
          !$acc loop seq
          do m = -nbmax, -1
            c = j+m
            if (c >= 1) then
              f = r(m)
              if (f /= 0._rp) then
                !$acc loop seq
                do n = 1, nbmax
                  if (m+n <= nbmax) r(m+n) = r(m+n) - f*band_wk(i,n,c,k)
                end do
                b = b - f*ph(i,c,k)
              end if
            end if
          end do
          d = 1._rp/r(0)
          !$acc loop seq
          do n = 1, nbmax
            band_wk(i,n,j,k) = r(n)*d
          end do
          ph(i,j,k) = b*d
        end do
        ! back substitution
        !$acc loop seq
        do j = ny_-1, 1, -1
          s = ph(i,j,k)
          !$acc loop seq
          do n = 1, nbmax
            if (j+n <= ny_) s = s - band_wk(i,n,j,k)*ph(i,j+n,k)
          end do
          ph(i,j,k) = s
        end do
      end do
    end do
  end subroutine band_solve
  !
  ! the same banded solve in the s-pencil, on the complex modes czs (nz, nxs, ny) seen as ph(nh, ny)
  ! with nh = nz*nxs: one thread per (kz, kx) pair, coalesced along kz; the real and imaginary parts
  ! have the same (real) matrix and are solved together. The padding modes (kx > nx/2) are set to
  ! zero. wk is the storage of band_wk
  subroutine band_solve_s(ph, wk, nh)
    integer,     intent(in)    :: nh
    complex(rp), intent(inout) :: ph(nh, ny)
    real(rp),    intent(inout) :: wk(nh, nbmax, ny)
    real(rp) :: r(-nbmax:nbmax), lam, br, bi, f, d, sr, si, norm
    integer  :: l, j, m, n, c, ny_, nh_, nz_, nxh, xo, ix, kz
    logical  :: zmode, pad
    ny_ = ny; nz_ = nz; nxh = nx/2 + 1; xo = xoffs; nh_ = nh
    norm = 1._rp/(real(nx,rp)*real(nz,rp))
    !$acc parallel loop gang vector default(present) private(r)
    do l = 1, nh_
      kz = mod(l-1, nz_) + 1
      ix = xo + (l-1)/nz_ + 1
      pad    = (ix > nxh)
      lam    = lamx(min(ix, nxh)) + lamz(kz)
      zmode  = (ix == 1 .and. kz == 1)
      !$acc loop seq
      do j = 1, ny_
        !$acc loop seq
        do m = -nbmax, nbmax
          r(m) = lyp(m,j)
        end do
        r(0) = r(0) + lam
        br = real(ph(l,j), rp)*norm
        bi = aimag(ph(l,j))*norm
        if (pad) then
          br = 0._rp; bi = 0._rp
        end if
        if (zmode .and. j == ny_) then
          r(:) = 0._rp; r(0) = 1._rp; br = 0._rp; bi = 0._rp
        end if
        !$acc loop seq
        do m = -nbmax, -1
          c = j+m
          if (c >= 1) then
            f = r(m)
            if (f /= 0._rp) then
              !$acc loop seq
              do n = 1, nbmax
                if (m+n <= nbmax) r(m+n) = r(m+n) - f*wk(l,n,c)
              end do
              br = br - f*real(ph(l,c), rp)
              bi = bi - f*aimag(ph(l,c))
            end if
          end if
        end do
        d = 1._rp/r(0)
        !$acc loop seq
        do n = 1, nbmax
          wk(l,n,j) = r(n)*d
        end do
        ph(l,j) = cmplx(br*d, bi*d, rp)
      end do
      !$acc loop seq
      do j = ny_-1, 1, -1
        sr = real(ph(l,j), rp)
        si = aimag(ph(l,j))
        !$acc loop seq
        do n = 1, nbmax
          if (j+n <= ny_) then
            sr = sr - wk(l,n,j)*real(ph(l,j+n), rp)
            si = si - wk(l,n,j)*aimag(ph(l,j+n))
          end if
        end do
        ph(l,j) = cmplx(sr, si, rp)
      end do
    end do
  end subroutine band_solve_s
end module mod_poisson
