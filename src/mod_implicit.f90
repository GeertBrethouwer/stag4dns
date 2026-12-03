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
! Each (x,z) column gives a banded system (half-bandwidth <= 4) solved
! directly without pivoting (one GPU thread per column, coalesced in i);
! I - c*Ly has a real spectrum >= 1 (Ly has real negative eigenvalues).
! The divergence-free projection follows as in the explicit scheme.
!-----------------------------------------------------------------------
module mod_implicit
  use mod_types
  use mod_decomp
  implicit none
  private
  public :: cn_rhs, helmholtz_y, helmholtz_y2
contains
  !
  ! right-hand side of the theta substage, stored in place into u, v, w;
  ! ruo, rvo, rwo are used as scratch and finally set to the new N
  ! cexp = (1-theta)*beta*dt*nu, ctot = beta*dt*nu; the old pressure gradient
  ! (incremental projection) is subtracted here as well: - pfac*grad(p), pfac = beta*dt
  subroutine cn_rhs(u, v, w, ru, rv, rw, ruo, rvo, rwo, lyu, lyu_bc, lyv, gdt, zdt, cexp, ctot, uwb, uwt, &
                    p, gpt, dx, dz, pfac)
    real(rp), intent(inout), dimension(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng) :: u, v, w, ruo, rvo, rwo
    real(rp), intent(in),    dimension(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng) :: ru, rv, rw
    real(rp), intent(in) :: lyu(-nbmax:nbmax,1:ny), lyu_bc(2,1:ny), lyv(-nbmax:nbmax,0:ny)
    real(rp), intent(in) :: gdt, zdt, cexp, ctot, uwb, uwt
    real(rp), intent(in) :: p(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng), gpt(-nbmax:nbmax,0:ny), dx, dz, pfac
    integer  :: i, j, k, m, nxl_, nzl_, ny_
    real(rp) :: su, sv, sw, fx, fz, gp
    nxl_ = nxl; nzl_ = nzl; ny_ = ny
    ! increment (reads u,v,w columns, writes only the scratch arrays)
    !$acc parallel loop collapse(3) default(present) private(su, sv, sw)
    do k = 1, nzl_
      do j = 1, ny_
        do i = 1, nxl_
          su = 0._rp
          sw = 0._rp
          !$acc loop seq
          do m = -nbmax, nbmax
            su = su + lyu(m,j)*u(i,j+m,k)
            sw = sw + lyu(m,j)*w(i,j+m,k)
          end do
          ruo(i,j,k) = gdt*ru(i,j,k) + zdt*ruo(i,j,k) + cexp*su + ctot*(lyu_bc(1,j)*uwb + lyu_bc(2,j)*uwt)
          rwo(i,j,k) = gdt*rw(i,j,k) + zdt*rwo(i,j,k) + cexp*sw
          if (j < ny_) then
            sv = 0._rp
            !$acc loop seq
            do m = -nbmax, nbmax
              sv = sv + lyv(m,j)*v(i,j+m,k)
            end do
            rvo(i,j,k) = gdt*rv(i,j,k) + zdt*rvo(i,j,k) + cexp*sv
          end if
        end do
      end do
    end do
    ! add to the old velocity minus the old pressure gradient; keep N for the next substage
    fx = pfac/dx; fz = pfac/dz
    !$acc parallel loop collapse(3) default(present) private(gp)
    do k = 1, nzl_
      do j = 1, ny_
        do i = 1, nxl_
          u(i,j,k) = u(i,j,k) + ruo(i,j,k) - fx*(a1*(p(i+1,j,k)-p(i,j,k)) - a3*(p(i+2,j,k)-p(i-1,j,k)))
          ruo(i,j,k) = ru(i,j,k)
          w(i,j,k) = w(i,j,k) + rwo(i,j,k) - fz*(a1*(p(i,j,k+1)-p(i,j,k)) - a3*(p(i,j,k+2)-p(i,j,k-1)))
          rwo(i,j,k) = rw(i,j,k)
          if (j < ny_) then
            gp = 0._rp
            !$acc loop seq
            do m = -nbmax, nbmax
              gp = gp + gpt(m,j)*p(i,j+m,k)
            end do
            v(i,j,k) = v(i,j,k) + rvo(i,j,k) - pfac*gp
            rvo(i,j,k) = rv(i,j,k)
          end if
        end do
      end do
    end do
  end subroutine cn_rhs
  !
  ! solve (I - c*A) x = f in place for rows ja..jz of every (x,z) column;
  ! A(m,j) couples row j to row j+m (entries outside ja..jz are ignored)
  subroutine helmholtz_y(f, a, la, lb, ja, jz, c, wk)
    integer,  intent(in) :: la, lb, ja, jz
    real(rp), intent(inout) :: f(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    real(rp), intent(in) :: a(-nbmax:nbmax, la:lb), c
    real(rp), intent(inout) :: wk(nxl, nbmax, ny, nzl)
    real(rp) :: r(-nbmax:nbmax), b, fac, d, s
    integer  :: i, j, k, m, n, q, nxl_, nzl_
    nxl_ = nxl; nzl_ = nzl
    !$acc parallel loop gang vector collapse(2) default(present) private(r)
    do k = 1, nzl_
      do i = 1, nxl_
        !$acc loop seq
        do j = ja, jz
          !$acc loop seq
          do m = -nbmax, nbmax
            if (j+m >= ja .and. j+m <= jz) then
              r(m) = -c*a(m,j)
            else
              r(m) = 0._rp
            end if
          end do
          r(0) = r(0) + 1._rp
          b = f(i,j,k)
          !$acc loop seq
          do m = -nbmax, -1
            q = j+m
            if (q >= ja) then
              fac = r(m)
              if (fac /= 0._rp) then
                !$acc loop seq
                do n = 1, nbmax
                  if (m+n <= nbmax) r(m+n) = r(m+n) - fac*wk(i,n,q,k)
                end do
                b = b - fac*f(i,q,k)
              end if
            end if
          end do
          d = 1._rp/r(0)
          !$acc loop seq
          do n = 1, nbmax
            wk(i,n,j,k) = r(n)*d
          end do
          f(i,j,k) = b*d
        end do
        !$acc loop seq
        do j = jz-1, ja, -1
          s = f(i,j,k)
          !$acc loop seq
          do n = 1, nbmax
            if (j+n <= jz) s = s - wk(i,n,j,k)*f(i,j+n,k)
          end do
          f(i,j,k) = s
        end do
      end do
    end do
  end subroutine helmholtz_y
  !
  ! as helmholtz_y for two fields with the same operator (u and w): one factorisation, two right-hand sides
  subroutine helmholtz_y2(f, g, a, la, lb, ja, jz, c, wk)
    integer,  intent(in) :: la, lb, ja, jz
    real(rp), intent(inout) :: f(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng), g(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    real(rp), intent(in) :: a(-nbmax:nbmax, la:lb), c
    real(rp), intent(inout) :: wk(nxl, nbmax, ny, nzl)
    real(rp) :: r(-nbmax:nbmax), bf, bg, fac, d, sf, sg
    integer  :: i, j, k, m, n, q, nxl_, nzl_
    nxl_ = nxl; nzl_ = nzl
    !$acc parallel loop gang vector collapse(2) default(present) private(r)
    do k = 1, nzl_
      do i = 1, nxl_
        !$acc loop seq
        do j = ja, jz
          !$acc loop seq
          do m = -nbmax, nbmax
            if (j+m >= ja .and. j+m <= jz) then
              r(m) = -c*a(m,j)
            else
              r(m) = 0._rp
            end if
          end do
          r(0) = r(0) + 1._rp
          bf = f(i,j,k); bg = g(i,j,k)
          !$acc loop seq
          do m = -nbmax, -1
            q = j+m
            if (q >= ja) then
              fac = r(m)
              if (fac /= 0._rp) then
                !$acc loop seq
                do n = 1, nbmax
                  if (m+n <= nbmax) r(m+n) = r(m+n) - fac*wk(i,n,q,k)
                end do
                bf = bf - fac*f(i,q,k)
                bg = bg - fac*g(i,q,k)
              end if
            end if
          end do
          d = 1._rp/r(0)
          !$acc loop seq
          do n = 1, nbmax
            wk(i,n,j,k) = r(n)*d
          end do
          f(i,j,k) = bf*d
          g(i,j,k) = bg*d
        end do
        !$acc loop seq
        do j = jz-1, ja, -1
          sf = f(i,j,k); sg = g(i,j,k)
          !$acc loop seq
          do n = 1, nbmax
            if (j+n <= jz) then
              sf = sf - wk(i,n,j,k)*f(i,j+n,k)
              sg = sg - wk(i,n,j,k)*g(i,j+n,k)
            end if
          end do
          f(i,j,k) = sf; g(i,j,k) = sg
        end do
      end do
    end do
  end subroutine helmholtz_y2
end module mod_implicit
