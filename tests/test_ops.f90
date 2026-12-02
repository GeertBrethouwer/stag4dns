!-----------------------------------------------------------------------
! test_ops: order of accuracy of the wall-normal operator tables on a
! stretched grid, and dump of the y-operators for eigenvalue analysis
!   run: mpirun -np 1 ./test_ops
!-----------------------------------------------------------------------
program test_ops
  use mpi
  use mod_types
  use mod_param, only: grid_type, grid_alpha
  use mod_decomp
  use mod_grid
  implicit none
  real(rp), parameter :: ly = 2._rp   ! wall distance; tests use y in [0,2] (yc, yf shifted by +1)
  integer :: ierr, it, n, j, m, iu
  integer, parameter :: nres = 5
  integer :: nys(nres) = [32, 64, 128, 256, 512]
  real(rp) :: e_lyu(nres), e_lyv(nres), e_dv(nres), e_gp(nres), e_lyp(nres), e_gw(nres), e_int(nres), e_bvp(nres), e_pbvp(nres)
  real(rp), allocatable :: amat(:,:), rhs(:)
  real(rp), allocatable :: f(:), g(:)
  real(rp) :: s, ex, ub, ut, k0
  call MPI_Init(ierr)
  grid_type = 'tanh'; grid_alpha = 3.6_rp
  k0 = 1.3_rp   ! test-function wavenumber
  do it = 1, nres
    n = nys(it)
    call decomp_init(8, n, 8, 1, 1)
    call grid_init()
    yc = yc + 1._rp; yf = yf + 1._rp   ! test functions are written for y in [0, 2]
    allocate(f(jlo:jhi), g(jlo:jhi))
    ! --- Lyu: f = sin(k0 y)+y^2, Dirichlet values at both walls
    f = 0
    do j = 1, ny
      f(j) = sin(k0*yc(j)) + yc(j)**2
    end do
    ub = sin(k0*0._rp); ut = sin(k0*ly) + ly**2
    e_lyu(it) = 0
    do j = 1, ny
      s = lyu_bc(1,j)*ub + lyu_bc(2,j)*ut
      do m = -nbmax, nbmax
        s = s + lyu(m,j)*f(j+m)
      end do
      ex = -k0**2*sin(k0*yc(j)) + 2
      e_lyu(it) = max(e_lyu(it), abs(s-ex))
    end do
    ! --- wall gradient
    s = gw_bot(0)*ub
    do m = 1, nbmax
      s = s + gw_bot(m)*f(m)
    end do
    e_gw(it) = abs(s - k0)
    ! --- Dv and Lyv: v = sin(pi y/ly)^2 * cos(k0 y)  (v = 0 at walls)
    g = 0
    do j = 0, ny
      g(j) = sin(pi*yf(j)/ly)**2*cos(k0*yf(j))
    end do
    e_dv(it) = 0
    do j = 1, ny
      s = 0
      do m = -nbmax, nbmax
        if (j+m >= 0 .and. j+m <= ny) s = s + dvt(m,j)*g(j+m)
      end do
      ex = (pi/ly)*sin(2*pi*yc(j)/ly)*cos(k0*yc(j)) - k0*sin(pi*yc(j)/ly)**2*sin(k0*yc(j))
      e_dv(it) = max(e_dv(it), abs(s-ex))
    end do
    e_lyv(it) = 0
    do j = 1, ny-1
      s = 0
      do m = -nbmax, nbmax
        if (j+m >= 0 .and. j+m <= ny) s = s + lyv(m,j)*g(j+m)
      end do
      ex = d2v(yf(j))
      e_lyv(it) = max(e_lyv(it), abs(s-ex))
    end do
    ! --- Gp and Lyp: p = cos(pi y/ly) (dp/dy = 0 at walls)
    f = 0
    do j = 1, ny
      f(j) = cos(pi*yc(j)/ly)
    end do
    e_gp(it) = 0
    do j = 1, ny-1
      s = 0
      do m = -nbmax, nbmax
        if (j+m >= 1 .and. j+m <= ny) s = s + gpt(m,j)*f(j+m)
      end do
      e_gp(it) = max(e_gp(it), abs(s + (pi/ly)*sin(pi*yf(j)/ly)))
    end do
    e_lyp(it) = 0
    do j = 1, ny
      s = 0
      do m = -nbmax, nbmax
        if (j+m >= 1 .and. j+m <= ny) s = s + lyp(m,j)*f(j+m)
      end do
      e_lyp(it) = max(e_lyp(it), abs(s + (pi/ly)**2*cos(pi*yc(j)/ly)))
    end do
    ! --- interior error of Lyu (rows away from the wall closures)
    f = 0
    do j = 1, ny
      f(j) = sin(k0*yc(j)) + yc(j)**2
    end do
    e_int(it) = 0
    do j = 6, ny-5
      s = 0
      do m = -nbmax, nbmax
        s = s + lyu(m,j)*f(j+m)
      end do
      e_int(it) = max(e_int(it), abs(s - (-k0**2*sin(k0*yc(j)) + 2)))
    end do
    ! --- BVP: Lyu u = u''(exact) with Dirichlet data -> error of the solution
    allocate(amat(ny,ny), rhs(ny))
    amat = 0
    do j = 1, ny
      do m = -nbmax, nbmax
        if (j+m >= 1 .and. j+m <= ny) amat(j,j+m) = lyu(m,j)
      end do
      rhs(j) = -k0**2*sin(k0*yc(j)) + 2 - lyu_bc(1,j)*ub - lyu_bc(2,j)*ut
    end do
    call gauss(amat, rhs, ny)
    e_bvp(it) = 0
    do j = 1, ny
      e_bvp(it) = max(e_bvp(it), abs(rhs(j) - (sin(k0*yc(j)) + yc(j)**2)))
    end do
    ! --- pressure BVP: (Lyp - I) p = f with exact p = cos(pi y/ly)
    amat = 0
    do j = 1, ny
      do m = -nbmax, nbmax
        if (j+m >= 1 .and. j+m <= ny) amat(j,j+m) = lyp(m,j)
      end do
      amat(j,j) = amat(j,j) - 1
      rhs(j) = -((pi/ly)**2 + 1)*cos(pi*yc(j)/ly)
    end do
    call gauss(amat, rhs, ny)
    e_pbvp(it) = 0
    do j = 1, ny
      e_pbvp(it) = max(e_pbvp(it), abs(rhs(j) - cos(pi*yc(j)/ly)))
    end do
    deallocate(amat, rhs)
    ! dump operators of the ny=64 grid for eigenvalue analysis
    if (n == 64) then
      open(newunit=iu, file='ops_ny64.txt', status='replace')
      write(iu,*) ny
      do j = 1, ny
        write(iu,'(9es24.16)') lyu(:,j)
      end do
      do j = 1, ny-1
        write(iu,'(9es24.16)') lyv(:,j)
      end do
      do j = 1, ny
        write(iu,'(9es24.16)') lyp(:,j)
      end do
      do j = 1, ny
        write(iu,'(es24.16)') hc(j)
      end do
      close(iu)
    end if
    deallocate(f, g)
    call grid_finalize()
    call decomp_finalize()
  end do
  write(*,'(a)') '   ny      err(Lyu)  ord   err(Lyv)  ord   err(Dv)   ord   err(Gp)   ord   err(Lyp)  ord   err(dudy_w) ord'
  do it = 1, nres
    if (it == 1) then
      write(*,'(i6,6(es10.2,6x))') nys(it), e_lyu(it), e_lyv(it), e_dv(it), e_gp(it), e_lyp(it), e_gw(it)
    else
      write(*,'(i6,6(es10.2,f5.2,1x))') nys(it), e_lyu(it), ord(e_lyu), e_lyv(it), ord(e_lyv), &
           e_dv(it), ord(e_dv), e_gp(it), ord(e_gp), e_lyp(it), ord(e_lyp), e_gw(it), ord(e_gw)
    end if
  end do
  write(*,*)
  write(*,'(a)') '   ny   Lyu interior  ord   Lyu BVP solution  ord   Lyp BVP solution  ord'
  do it = 1, nres
    if (it == 1) then
      write(*,'(i6,3(es12.2,6x))') nys(it), e_int(it), e_bvp(it), e_pbvp(it)
    else
      write(*,'(i6,3(es12.2,f5.2,1x))') nys(it), e_int(it), ord(e_int), e_bvp(it), ord(e_bvp), e_pbvp(it), ord(e_pbvp)
    end if
  end do
  call MPI_Finalize(ierr)
contains
  subroutine gauss(a, b, n)
    integer, intent(in) :: n
    real(rp), intent(inout) :: a(n,n), b(n)
    integer :: i, k, ip
    real(rp) :: f, t(n), tb
    do k = 1, n
      ip = maxloc(abs(a(k:n,k)),1) + k - 1
      t = a(k,:); a(k,:) = a(ip,:); a(ip,:) = t
      tb = b(k); b(k) = b(ip); b(ip) = tb
      do i = k+1, n
        f = a(i,k)/a(k,k)
        a(i,k:n) = a(i,k:n) - f*a(k,k:n)
        b(i) = b(i) - f*b(k)
      end do
    end do
    do i = n, 1, -1
      b(i) = (b(i) - sum(a(i,i+1:n)*b(i+1:n)))/a(i,i)
    end do
  end subroutine gauss
  real(rp) function ord(e)
    real(rp), intent(in) :: e(:)
    ord = log(e(it-1)/e(it))/log(2._rp)
  end function ord
  real(rp) function d2v(y)
    ! d2/dy2 of sin(a y)^2 cos(k0 y), a = pi/ly
    real(rp), intent(in) :: y
    real(rp) :: a, s2, ds2, dds2
    a = pi/ly
    s2 = sin(a*y)**2; ds2 = a*sin(2*a*y); dds2 = 2*a**2*cos(2*a*y)
    d2v = dds2*cos(k0*y) - 2*ds2*k0*sin(k0*y) - s2*k0**2*cos(k0*y)
  end function d2v
end program test_ops
