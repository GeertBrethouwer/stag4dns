!-----------------------------------------------------------------------
! stag4dns -- implicit (theta-method) wall-normal viscous term
!
! IMEX RK3/theta substage k (beta_k = gamma_k + zeta_k, theta = visc_theta;
! 0.5 = Crank-Nicolson, 1 = backward Euler):
!
!   (I - theta*c Ly) u* = u + dt*(gamma_k N^(k-1) + zeta_k N^(k-2))
!                         + (1-theta)*c Ly u + c b,          c = beta_k*dt*nu
!
! N : explicit terms (convection, x/z diffusion, forcing),
! Ly: 4th-order wall-normal Laplacian table (lyu at centres for u,w;
!     lyv at interior faces for v), b: wall-velocity contribution of Ly
!     (only for u: moving walls; known at both time levels).
! Every (x,z) column has the SAME banded matrix I - c*Ly (half-bandwidth
! <= 4; the tables depend on y only): it is factorised once per call
! (LU without pivoting, a table of ny x 9 numbers, on the host), and each
! column is then solved by one GPU thread (coalesced in i) with the last
! four values kept in registers.  I - c*Ly has a real spectrum >= 1 (Ly has
! real negative eigenvalues).  The right-hand side is assembled in the
! momentum kernel (mod_rhs, fused with the RK update and the old pressure
! gradient); the divergence-free projection follows as in the explicit scheme.
!-----------------------------------------------------------------------
module mod_implicit
  use mod_types
  use mod_decomp
  implicit none
  private
  public :: implicit_init, helmholtz_y, helmholtz_oop, helmholtz_oop2
  ! LU factors of I - c*A for the rows ja..jz: ft(m<0,j) multipliers of L, ft(0,j) = 1/pivot,
  ! ft(n>0,j) = U(j,j+n)/pivot; zero where the band leaves ja..jz
  real(rp), allocatable :: ft(:,:)
contains
  !
  subroutine implicit_init()
    if (nbmax /= 4) call abort_run('mod_implicit: the column solvers assume nbmax = 4')
    allocate(ft(-nbmax:nbmax, 0:ny))
    ft = 0
    !$acc enter data copyin(ft)
  end subroutine implicit_init
  !
  ! factorisation of I - c*A (rows ja..jz; A(m,j) couples row j to row j+m) on the host, copied to the GPU
  subroutine factor(a, la, lb, ja, jz, c)
    integer,  intent(in) :: la, lb, ja, jz
    real(rp), intent(in) :: a(-nbmax:nbmax, la:lb), c
    real(rp) :: r(-nbmax:nbmax), fac
    integer  :: j, m, n, q
    ft = 0
    do j = ja, jz
      do m = -nbmax, nbmax
        r(m) = 0._rp
        if (j+m >= ja .and. j+m <= jz) r(m) = -c*a(m,j)
      end do
      r(0) = r(0) + 1._rp
      do m = -nbmax, -1
        q = j+m
        fac = 0._rp
        if (q >= ja) then
          fac = r(m)
          do n = 1, nbmax
            if (m+n <= nbmax) r(m+n) = r(m+n) - fac*ft(n,q)
          end do
        end if
        ft(m,j) = fac
      end do
      ft(0,j) = 1._rp/r(0)
      do n = 1, nbmax
        ft(n,j) = r(n)*ft(0,j)
      end do
    end do
    !$acc update device(ft)
  end subroutine factor
  !
  ! solve (I - c*A) x = f in place for rows ja..jz of every (x,z) column (scalars)
  subroutine helmholtz_y(f, a, la, lb, ja, jz, c)
    integer,  intent(in) :: la, lb, ja, jz
    real(rp), intent(inout) :: f(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    real(rp), intent(in) :: a(-nbmax:nbmax, la:lb), c
    real(rp) :: x, x1, x2, x3, x4
    integer  :: i, j, k, nxl_, nzl_
    nxl_ = nxl; nzl_ = nzl
    call factor(a, la, lb, ja, jz, c)
    !$acc parallel loop gang vector collapse(2) default(present) private(x, x1, x2, x3, x4)
    do k = 1, nzl_
      do i = 1, nxl_
        x1 = 0; x2 = 0; x3 = 0; x4 = 0
        !$acc loop seq
        do j = ja, jz
          x = (f(i,j,k) - ft(-1,j)*x1 - ft(-2,j)*x2 - ft(-3,j)*x3 - ft(-4,j)*x4)*ft(0,j)
          f(i,j,k) = x
          x4 = x3; x3 = x2; x2 = x1; x1 = x
        end do
        x1 = 0; x2 = 0; x3 = 0; x4 = 0
        !$acc loop seq
        do j = jz, ja, -1
          x = f(i,j,k) - ft(1,j)*x1 - ft(2,j)*x2 - ft(3,j)*x3 - ft(4,j)*x4
          f(i,j,k) = x
          x4 = x3; x3 = x2; x2 = x1; x1 = x
        end do
      end do
    end do
  end subroutine helmholtz_y
  !
  ! out of place: (I - c*A) xo = fi for rows ja..jz (v: right-hand side in rv, solution into v)
  subroutine helmholtz_oop(fi, xo, a, la, lb, ja, jz, c)
    integer,  intent(in) :: la, lb, ja, jz
    real(rp), intent(in)    :: fi(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    real(rp), intent(inout) :: xo(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    real(rp), intent(in) :: a(-nbmax:nbmax, la:lb), c
    real(rp) :: x, x1, x2, x3, x4
    integer  :: i, j, k, nxl_, nzl_
    nxl_ = nxl; nzl_ = nzl
    call factor(a, la, lb, ja, jz, c)
    !$acc parallel loop gang vector collapse(2) default(present) private(x, x1, x2, x3, x4)
    do k = 1, nzl_
      do i = 1, nxl_
        x1 = 0; x2 = 0; x3 = 0; x4 = 0
        !$acc loop seq
        do j = ja, jz
          x = (fi(i,j,k) - ft(-1,j)*x1 - ft(-2,j)*x2 - ft(-3,j)*x3 - ft(-4,j)*x4)*ft(0,j)
          xo(i,j,k) = x
          x4 = x3; x3 = x2; x2 = x1; x1 = x
        end do
        x1 = 0; x2 = 0; x3 = 0; x4 = 0
        !$acc loop seq
        do j = jz, ja, -1
          x = xo(i,j,k) - ft(1,j)*x1 - ft(2,j)*x2 - ft(3,j)*x3 - ft(4,j)*x4
          xo(i,j,k) = x
          x4 = x3; x3 = x2; x2 = x1; x1 = x
        end do
      end do
    end do
  end subroutine helmholtz_oop
  !
  ! as helmholtz_oop for two fields with the same operator (u and w: right-hand sides in ru, rw)
  subroutine helmholtz_oop2(fi, gi, xo, yo, a, la, lb, ja, jz, c)
    integer,  intent(in) :: la, lb, ja, jz
    real(rp), intent(in),    dimension(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng) :: fi, gi
    real(rp), intent(inout), dimension(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng) :: xo, yo
    real(rp), intent(in) :: a(-nbmax:nbmax, la:lb), c
    real(rp) :: x, x1, x2, x3, x4, y, y1, y2, y3, y4
    integer  :: i, j, k, nxl_, nzl_
    nxl_ = nxl; nzl_ = nzl
    call factor(a, la, lb, ja, jz, c)
    !$acc parallel loop gang vector collapse(2) default(present) &
    !$acc private(x, x1, x2, x3, x4, y, y1, y2, y3, y4)
    do k = 1, nzl_
      do i = 1, nxl_
        x1 = 0; x2 = 0; x3 = 0; x4 = 0; y1 = 0; y2 = 0; y3 = 0; y4 = 0
        !$acc loop seq
        do j = ja, jz
          x = (fi(i,j,k) - ft(-1,j)*x1 - ft(-2,j)*x2 - ft(-3,j)*x3 - ft(-4,j)*x4)*ft(0,j)
          y = (gi(i,j,k) - ft(-1,j)*y1 - ft(-2,j)*y2 - ft(-3,j)*y3 - ft(-4,j)*y4)*ft(0,j)
          xo(i,j,k) = x; yo(i,j,k) = y
          x4 = x3; x3 = x2; x2 = x1; x1 = x
          y4 = y3; y3 = y2; y2 = y1; y1 = y
        end do
        x1 = 0; x2 = 0; x3 = 0; x4 = 0; y1 = 0; y2 = 0; y3 = 0; y4 = 0
        !$acc loop seq
        do j = jz, ja, -1
          x = xo(i,j,k) - ft(1,j)*x1 - ft(2,j)*x2 - ft(3,j)*x3 - ft(4,j)*x4
          y = yo(i,j,k) - ft(1,j)*y1 - ft(2,j)*y2 - ft(3,j)*y3 - ft(4,j)*y4
          xo(i,j,k) = x; yo(i,j,k) = y
          x4 = x3; x3 = x2; x2 = x1; x1 = x
          y4 = y3; y3 = y2; y2 = y1; y1 = y
        end do
      end do
    end do
  end subroutine helmholtz_oop2
end module mod_implicit
