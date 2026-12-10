!-----------------------------------------------------------------------
! test_conv: accuracy of the convective (divergence-form) and viscous
! terms against analytic fields.  Exact d(u_j u_i)/dx_j and Laplacian are
! obtained from the analytic functions with a 6th-order central
! difference (step 1e-3, error ~1e-15).  Reports max errors in the
! interior (>= 5 cells from the walls) and globally, for 3 resolutions.
!   run: mpirun -np 1 ./test_conv
!-----------------------------------------------------------------------
program test_conv
  use mpi
  use mod_types
  use mod_param, only: lx, lz, grid_type, grid_alpha
  use mod_decomp
  use mod_grid
  use mod_rhs
  use mod_scalar
  implicit none
  real(rp), parameter :: ly = 2._rp   ! wall distance; tests use y in [0,2] (yc, yf shifted by +1)
  integer :: ierr, it, nn
  integer, parameter :: nres = 3
  integer :: ns(nres) = [16, 32, 64]
  real(rp) :: eci(3,nres), ecg(3,nres), evi(3,nres), esc(3,nres)
  call MPI_Init(ierr)
  lx = 2*pi; lz = 2*pi; grid_type = 'tanh'; grid_alpha = 3.0_rp
  do it = 1, nres
    nn = ns(it)
    call decomp_init(nn, nn, nn, 1, 1)
    call grid_init()
    yc = yc + 1._rp; yf = yf + 1._rp   ! test functions are written for y in [0, 2]
    call run_case(eci(:,it), ecg(:,it), evi(:,it), esc(:,it))
    call grid_finalize()
    call decomp_finalize()
  end do
  write(*,'(a)') ' convective term, max error (interior | global) and order'
  write(*,'(a)') '    n     u-eq int        v-eq int        w-eq int        u-eq glob       v-eq glob       w-eq glob'
  call table(eci, ecg)
  write(*,'(a)') ' viscous term, max error (interior), order'
  call table(evi, evi)
  write(*,'(a)') ' scalar: convection (global), diffusion (interior), diffusion (global; wall rows 2nd-order local, solution 4th), order'
  call table(esc, esc)
  call MPI_Finalize(ierr)
contains
  subroutine table(a, b)
    real(rp), intent(in) :: a(3,nres), b(3,nres)
    integer :: k, q
    do k = 1, nres
      if (k == 1) then
        write(*,'(i6,6(es10.2,6x))') ns(k), a(:,k), b(:,k)
      else
        write(*,'(i6,6(es10.2,f5.2,1x))') ns(k), (a(q,k), log(a(q,k-1)/a(q,k))/log(2._rp), q=1,3), &
             (b(q,k), log(b(q,k-1)/b(q,k))/log(2._rp), q=1,3)
      end if
    end do
  end subroutine table
  ! analytic velocity: u,w vanish at the walls; v ~ y^2 at the walls
  real(rp) function fa(c, x, y, z)
    integer, intent(in) :: c
    real(rp), intent(in) :: x, y, z
    real(rp) :: s
    s = sin(pi*y/ly)
    select case (c)
    case (1); fa = s*(1 + 0.5_rp*y) + 0.3_rp*s*sin(x)*cos(2*z) + 0.2_rp*s*cos(y)*sin(z)
    case (2); fa = s**2*(0.4_rp*cos(x)*sin(z) + 0.25_rp*sin(2*x+z))
    case (4); fa = y/ly + 0.5_rp*s*(cos(x)*sin(2*z) + 0.4_rp*cos(2*y)*sin(x+z))   ! scalar, 0 and 1 at the walls
    case default; fa = 0.35_rp*s*cos(x)*cos(z) + 0.15_rp*s*y*sin(x+z)
    end select
  end function fa
  real(rp) function d1(c1, c2, dir, x, y, z)
    ! d/dx_dir of fa(c1)*fa(c2)
    integer, intent(in) :: c1, c2, dir
    real(rp), intent(in) :: x, y, z
    real(rp), parameter :: h = 1.e-3_rp
    real(rp) :: e(3), q(-3:3)
    integer :: m
    e = 0; e(dir) = 1
    do m = -3, 3
      if (m == 0) cycle
      q(m) = fa(c1, x+m*h*e(1), y+m*h*e(2), z+m*h*e(3))*fa(c2, x+m*h*e(1), y+m*h*e(2), z+m*h*e(3))
    end do
    d1 = (45*(q(1)-q(-1)) - 9*(q(2)-q(-2)) + (q(3)-q(-3)))/(60*h)
  end function d1
  real(rp) function lap(c, x, y, z)
    integer, intent(in) :: c
    real(rp), intent(in) :: x, y, z
    real(rp), parameter :: h = 1.e-3_rp
    real(rp) :: e(3), q(-3:3)
    integer :: m, dir
    lap = 0
    do dir = 1, 3
      e = 0; e(dir) = 1
      do m = -3, 3
        q(m) = fa(c, x+m*h*e(1), y+m*h*e(2), z+m*h*e(3))
      end do
      lap = lap + (2*(q(3)+q(-3)) - 27*(q(2)+q(-2)) + 270*(q(1)+q(-1)) - 490*q(0))/(180*h*h)
    end do
  end function lap
  subroutine run_case(eint, eglob, evis, escal)
    real(rp), intent(out) :: eint(3), eglob(3), evis(3), escal(3)
    real(rp), allocatable, dimension(:,:,:) :: u, v, w, ru, rv, rw, vu, vv, vw
    integer :: i, j, k
    real(rp) :: x, y, z, ex, er
    real(rp), allocatable :: sc(:,:,:), rs1(:,:,:), rs2(:,:,:)
    allocate(u(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng))
    allocate(v, w, ru, rv, rw, vu, vv, vw, sc, rs1, rs2, mold=u)
    u = 0; v = 0; w = 0
    do k = 1, nz
      do j = 1, ny
        do i = 1, nx
          u(i,j,k) = fa(1, i*dx, yc(j), (k-0.5_rp)*dz)
          w(i,j,k) = fa(3, (i-0.5_rp)*dx, yc(j), k*dz)
          if (j < ny) v(i,j,k) = fa(2, (i-0.5_rp)*dx, yf(j), (k-0.5_rp)*dz)
        end do
      end do
    end do
    !$acc enter data copyin(u, v, w) create(ru, rv, rw, vu, vv, vw)
    call update_bcs(u, v, w, 0._rp, 0._rp)
    ! convection only (nu = 0)
    call momentum_rhs(u, v, w, ru, rv, rw, hc, hf, lyu, lyu_bc, lyv, dx, dz, 0._rp, 0._rp, 0._rp, 0._rp, 1._rp)
    ! viscous only: rhs(nu=1) - rhs(nu=0)
    call momentum_rhs(u, v, w, vu, vv, vw, hc, hf, lyu, lyu_bc, lyv, dx, dz, 1._rp, 0._rp, 0._rp, 0._rp, 1._rp)
    !$acc update self(ru, rv, rw, vu, vv, vw)
    ! scalar
    sc = 0
    do k = 1, nz
      do j = 1, ny
        do i = 1, nx
          sc(i,j,k) = fa(4, (i-0.5_rp)*dx, yc(j), (k-0.5_rp)*dz)
        end do
      end do
    end do
    !$acc enter data copyin(sc) create(rs1, rs2)
    call update_bcs_s(sc, 'D', 'D', 0._rp, 1._rp, yc)
    call scalar_rhs(0, u, v, w, sc, rs1, rs1, hc, lyu, lyu_bc, dx, dz, 0._rp, 0._rp, 0._rp, 0._rp, 1._rp, 1._rp, &
                    0._rp, 0._rp, 0._rp, 0._rp)
    call scalar_rhs(0, u, v, w, sc, rs2, rs2, hc, lyu, lyu_bc, dx, dz, 1._rp, 0._rp, 0._rp, 0._rp, 1._rp, 1._rp, &
                    0._rp, 0._rp, 0._rp, 0._rp)
    !$acc update self(rs1, rs2)
    escal = 0
    do k = 1, nz
      do j = 1, ny
        do i = 1, nx
          x = (i-0.5_rp)*dx; y = yc(j); z = (k-0.5_rp)*dz
          ex = d1(1,4,1,x,y,z) + d1(2,4,2,x,y,z) + d1(3,4,3,x,y,z)
          escal(1) = max(escal(1), abs(-rs1(i,j,k) - ex))
          escal(3) = max(escal(3), abs(rs2(i,j,k) - rs1(i,j,k) - lap(4,x,y,z)))
          if (j > 5 .and. j <= ny-5) escal(2) = max(escal(2), abs(rs2(i,j,k) - rs1(i,j,k) - lap(4,x,y,z)))
        end do
      end do
    end do
    !$acc exit data delete(sc, rs1, rs2)
    eint = 0; eglob = 0; evis = 0
    do k = 1, nz
      do j = 1, ny
        do i = 1, nx
          ! u-equation
          x = i*dx; y = yc(j); z = (k-0.5_rp)*dz
          ex = d1(1,1,1,x,y,z) + d1(2,1,2,x,y,z) + d1(3,1,3,x,y,z)
          er = abs(-ru(i,j,k) - ex); eglob(1) = max(eglob(1), er)
          if (j > 5 .and. j <= ny-5) eint(1) = max(eint(1), er)
          if (j > 5 .and. j <= ny-5) evis(1) = max(evis(1), abs(vu(i,j,k)-ru(i,j,k) - lap(1,x,y,z)))
          ! w-equation
          x = (i-0.5_rp)*dx; z = k*dz
          ex = d1(1,3,1,x,y,z) + d1(2,3,2,x,y,z) + d1(3,3,3,x,y,z)
          er = abs(-rw(i,j,k) - ex); eglob(3) = max(eglob(3), er)
          if (j > 5 .and. j <= ny-5) eint(3) = max(eint(3), er)
          if (j > 5 .and. j <= ny-5) evis(3) = max(evis(3), abs(vw(i,j,k)-rw(i,j,k) - lap(3,x,y,z)))
          ! v-equation
          if (j < ny) then
            x = (i-0.5_rp)*dx; y = yf(j); z = (k-0.5_rp)*dz
            ex = d1(1,2,1,x,y,z) + d1(2,2,2,x,y,z) + d1(3,2,3,x,y,z)
            er = abs(-rv(i,j,k) - ex); eglob(2) = max(eglob(2), er)
            if (j > 5 .and. j < ny-5) eint(2) = max(eint(2), er)
            if (j > 5 .and. j < ny-5) evis(2) = max(evis(2), abs(vv(i,j,k)-rv(i,j,k) - lap(2,x,y,z)))
          end if
        end do
      end do
    end do
    !$acc exit data delete(u, v, w, ru, rv, rw, vu, vv, vw)
  end subroutine run_case
end program test_conv
