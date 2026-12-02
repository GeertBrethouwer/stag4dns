!-----------------------------------------------------------------------
! test_poisson: the 3D solver must invert the discrete operator D*G
! exactly (to round-off) for any decomposition.  A random pressure
! p_true is differentiated with the code's own gradient and divergence
! kernels, the Poisson problem is solved, and p - p_true is compared
! (up to the arbitrary constant).
!   run: mpirun -np N ./test_poisson [p1 p2]
!-----------------------------------------------------------------------
program test_poisson
  use mpi
  use mod_types
  use mod_param, only: lx, lz, grid_type, grid_alpha
  use mod_decomp
  use mod_grid
  use mod_poisson
  use mod_rhs
  use mod_diag, only: max_divergence
  implicit none
  real(rp), parameter :: ly = 2._rp   ! wall distance; tests use y in [0,2] (yc, yf shifted by +1)
  real(rp), allocatable, dimension(:,:,:) :: u, v, w, p, py, pt
  integer :: ierr, i, j, k, ip1, ip2, ig, kg
  real(rp) :: err, gerr, shift, gshift, dmax, t, t0
  character(len=16) :: arg
  call MPI_Init(ierr)
  ip1 = 0; ip2 = 0
  if (command_argument_count() >= 2) then
    call get_command_argument(1, arg); read(arg,*) ip1
    call get_command_argument(2, arg); read(arg,*) ip2
  end if
  lx = 2*pi; lz = pi; grid_type = 'tanh'; grid_alpha = 4.0_rp
  call decomp_init(48, 40, 24, ip1, ip2)
  call grid_init()
    yc = yc + 1._rp; yf = yf + 1._rp   ! test functions are written for y in [0, 2]
  call poisson_init()
  allocate(u(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng), v(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng), &
           w(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng), p(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng), &
           py(nxl,ny,nzl), pt(nxl,ny,nzl))
  u = 0; v = 0; w = 0; p = 0
  do k = 1, nzl
    kg = koff+k
    do j = 1, ny
      do i = 1, nxl
        ig = ioff+i
        t = sin(ig*12.9898_rp + j*78.233_rp + kg*37.719_rp)*43758.5453_rp
        pt(i,j,k) = t - floor(t) - 0.5_rp
        p(i,j,k) = pt(i,j,k)
      end do
    end do
  end do
  !$acc enter data copyin(u, v, w, p, py)
  call halo_xz(p)
  ! u = -(-1)*grad p = grad p
  call correct_vel(u, v, w, p, gpt, dx, dz, -1._rp)
  call update_bcs(u, v, w, 0._rp, 0._rp)
  call divergence(u, v, w, dvt, dx, dz, 1._rp, py)
  t0 = MPI_Wtime()
  call poisson_solve(py)
  t = MPI_Wtime() - t0
  !$acc update self(py)
  ! remove the constant
  shift = sum(py - pt)
  call MPI_Allreduce(shift, gshift, 1, MPI_DOUBLE_PRECISION, MPI_SUM, comm_cart, ierr)
  gshift = gshift/(real(nx,rp)*ny*nz)
  err = maxval(abs(py - pt - gshift))
  call MPI_Allreduce(err, gerr, 1, MPI_DOUBLE_PRECISION, MPI_MAX, comm_cart, ierr)
  ! projection test: make (u,v,w) = grad p + random solenoidal-free part, project, check div
  !$acc parallel loop collapse(3) default(present)
  do k = 1, nzl
    do j = 1, ny
      do i = 1, nxl
        p(i,j,k) = py(i,j,k)
      end do
    end do
  end do
  call halo_xz(p)
  call correct_vel(u, v, w, p, gpt, dx, dz, 1._rp)
  call update_bcs(u, v, w, 0._rp, 0._rp)
  call divergence(u, v, w, dvt, dx, dz, 1._rp, py)
  dmax = max_divergence(py)
  if (myid == 0) then
    write(*,'(a,2i4,a,es10.3,a,es10.3,a,es10.3,a)') ' p1,p2 =', p1, p2, '   max|p - p_exact| =', gerr, &
         '   max|div| after projection =', dmax, '   (solve ', t, ' s)'
    if (gerr < 1.e-9_rp .and. dmax < 1.e-9_rp) then
      write(*,*) 'PASS'
    else
      write(*,*) 'FAIL'
    end if
  end if
  !$acc exit data delete(u, v, w, p, py)
  call poisson_finalize()
  call grid_finalize()
  call decomp_finalize()
  call MPI_Finalize(ierr)
end program test_poisson
