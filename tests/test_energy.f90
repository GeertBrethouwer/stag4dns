!-----------------------------------------------------------------------
! test_energy: discrete kinetic-energy conservation of the convective
! operator.  For a divergence-free field and nu = 0 the energy production
!   P = sum( hc*u*ru + hf*v*rv + hc*w*rw )
! must vanish.  Reported: P / sum|.| (relative), for
!   (a) a random field, (b) a smooth field with physical near-wall
!       behaviour (u ~ y, v ~ y^2), (c) a solenoidal field vanishing near the walls.
! The same is reported for the scalar variance:  sum( hc*theta*C(theta) ).
!   run: mpirun -np N ./test_energy
!-----------------------------------------------------------------------
program test_energy
  use mpi
  use mod_types
  use mod_param, only: lx, lz, grid_type, grid_alpha
  use mod_decomp
  use mod_grid
  use mod_poisson
  use mod_rhs
  use mod_scalar
  implicit none
  real(rp), parameter :: ly = 2._rp   ! wall distance; tests use y in [0,2] (yc, yf shifted by +1)
  real(rp), allocatable, dimension(:,:,:) :: u, v, w, p, ru, rv, rw, py, sc, rs
  integer :: ierr, icase, nyarg
  character(len=16) :: arg
  real(rp) :: prod, sabs, g(2)
  call MPI_Init(ierr)
  lx = 2*pi; lz = pi; grid_type = 'tanh'; grid_alpha = 3.6_rp
  nyarg = 48
  if (command_argument_count() >= 1) then
    call get_command_argument(1, arg); read(arg,*) nyarg
  end if
  call decomp_init(32, nyarg, 32, 0, 0)
  call grid_init()
    yc = yc + 1._rp; yf = yf + 1._rp   ! test functions are written for y in [0, 2]
  call poisson_init()
  allocate(u(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng), v(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng), &
           w(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng), p(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng), &
           ru(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng), rv(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng), &
           rw(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng), py(nxl,ny,nzl))
  allocate(sc, rs, mold=u)
  u = 0; v = 0; w = 0; p = 0; ru = 0; rv = 0; rw = 0; py = 0; sc = 0; rs = 0
  !$acc enter data copyin(u, v, w, p, ru, rv, rw, py, sc, rs)
  do icase = 1, 3
    if (icase == 3 .and. nproc > 1) cycle
    if (icase < 3) call make_field(icase)
    if (icase == 3) call make_stream_field()
    call momentum_rhs(u, v, w, ru, rv, rw, hc, hf, lyu, lyu_bc, lyv, dx, dz, 0._rp, 0._rp, 0._rp, 0._rp, 1._rp)
    call energy_production(prod, sabs)
    call MPI_Allreduce([prod, sabs], g, 2, MPI_DOUBLE_PRECISION, MPI_SUM, comm_cart, ierr)
    if (myid == 0) write(*,'(a,i2,a,es11.3,a,es11.3)') ' case', icase, ':  sum(u.C(u)) =', g(1), &
         '   relative to sum|u.C(u)| =', g(1)/g(2)
    ! scalar variance: random scalar, walls theta = 0
    call make_scalar()
    call scalar_rhs(0, u, v, w, sc, rs, rs, hc, lyu, lyu_bc, dx, dz, 0._rp, 0._rp, 0._rp, 0._rp, 0._rp, 1._rp, &
                    0._rp, 0._rp, 0._rp, 0._rp)
    call scalar_production(prod, sabs)
    call MPI_Allreduce([prod, sabs], g, 2, MPI_DOUBLE_PRECISION, MPI_SUM, comm_cart, ierr)
    if (myid == 0) write(*,'(a,i2,a,es11.3,a,es11.3)') ' case', icase, ':  sum(s.C(s)) =', g(1), &
         '   relative to sum|s.C(s)| =', g(1)/g(2)
  end do
  call MPI_Finalize(ierr)
contains
  subroutine make_field(icase)
    integer, intent(in) :: icase
    integer :: i, j, k, ig, kg
    real(rp) :: t, x, z, y, env
    !$acc update self(u, v, w)
    do k = 1, nzl
      kg = koff+k
      do j = 1, ny
        do i = 1, nxl
          ig = ioff+i
          if (icase == 1) then
            u(i,j,k) = r(ig,j,kg,1); w(i,j,k) = r(ig,j,kg,3)
            if (j < ny) v(i,j,k) = r(ig,j,kg,2)
          else
            x = ig*dx; z = (kg-0.5_rp)*dz; y = yc(j)
            env = sin(pi*y/ly)
            u(i,j,k) = env*(1 + 0.3_rp*sin(2*x)*cos(3*z) + 0.2_rp*cos(x+2*z))
            x = (ig-0.5_rp)*dx; z = kg*dz
            w(i,j,k) = env*(0.4_rp*cos(x)*sin(2*z) + 0.1_rp*sin(3*x-z))
            x = (ig-0.5_rp)*dx; z = (kg-0.5_rp)*dz; y = yf(j)
            if (j < ny) v(i,j,k) = sin(pi*y/ly)**2*(0.3_rp*sin(x)*cos(2*z) + 0.2_rp*cos(2*x+z))
          end if
        end do
      end do
    end do
    !$acc update device(u, v, w)
    call update_bcs(u, v, w, 0._rp, 0._rp)
    ! project onto the discretely divergence-free space
    call divergence(u, v, w, dvt, dx, dz, 1._rp, py)
    call poisson_solve(py)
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
    if (.false.) t = 0
  end subroutine make_field
  ! discretely solenoidal field from streamfunctions psi (x-y) and chi (z-y),
  ! vanishing within 6 cells of the walls -> only interior stencils act
  subroutine make_stream_field()
    real(rp) :: psi(-2:nx+3, -2:ny+3, nz), chi(nx, -2:ny+3, -2:nz+3), d
    integer :: i, j, k, ii, kk
    psi = 0; chi = 0
    do k = 1, nz
      do j = 7, ny-7
        do i = 1, nx
          psi(i,j,k) = r(i,j,k,7); chi(i,j,k) = r(i,j,k,8)
        end do
      end do
    end do
    psi(-2:0,:,:) = psi(nx-2:nx,:,:); psi(nx+1:nx+3,:,:) = psi(1:3,:,:)
    chi(:,:,-2:0) = chi(:,:,nz-2:nz); chi(:,:,nz+1:nz+3) = chi(:,:,1:3)
    !$acc update self(u, v, w)
    u = 0; v = 0; w = 0
    do k = 1, nz
      do j = 1, ny
        do i = 1, nx
          u(i,j,k) = (a1*(psi(i,j,k)-psi(i,j-1,k)) - a3*(psi(i,j+1,k)-psi(i,j-2,k)))/hc(j)
          w(i,j,k) = (a1*(chi(i,j,k)-chi(i,j-1,k)) - a3*(chi(i,j+1,k)-chi(i,j-2,k)))/hc(j)
          if (j < ny) then
            d = (a1*(psi(i,j,k)-psi(i-1,j,k)) - a3*(psi(i+1,j,k)-psi(i-2,j,k)))/dx &
              + (a1*(chi(i,j,k)-chi(i,j,k-1)) - a3*(chi(i,j,k+1)-chi(i,j,k-2)))/dz
            v(i,j,k) = -d
          end if
        end do
      end do
    end do
    if (.false.) ii = 0; if (.false.) kk = 0
    !$acc update device(u, v, w)
    call update_bcs(u, v, w, 0._rp, 0._rp)
    call divergence(u, v, w, dvt, dx, dz, 1._rp, py)
    write(*,'(a,es10.2)') '   case 3: max|div| of streamfunction field =', maxval(abs(py))
  end subroutine make_stream_field
  subroutine make_scalar()
    integer :: i, j, k
    !$acc update self(sc)
    do k = 1, nzl
      do j = 1, ny
        do i = 1, nxl
          sc(i,j,k) = r(ioff+i, j, koff+k, 9)
        end do
      end do
    end do
    !$acc update device(sc)
    call update_bcs_s(sc, 'D', 'D', 0._rp, 0._rp, yc)
  end subroutine make_scalar
  subroutine scalar_production(prod, sabs)
    real(rp), intent(out) :: prod, sabs
    integer :: i, j, k
    prod = 0; sabs = 0
    !$acc parallel loop collapse(3) default(present) reduction(+:prod,sabs)
    do k = 1, nzl
      do j = 1, ny
        do i = 1, nxl
          prod = prod + hc(j)*sc(i,j,k)*rs(i,j,k)
          sabs = sabs + hc(j)*abs(sc(i,j,k)*rs(i,j,k))
        end do
      end do
    end do
  end subroutine scalar_production
  pure real(rp) function r(ig, j, kg, c)
    integer, intent(in) :: ig, j, kg, c
    real(rp) :: t
    t = sin(ig*12.9898_rp + j*78.233_rp + kg*37.719_rp + c*4.581_rp)*43758.5453_rp
    r = t - floor(t) - 0.5_rp
  end function r
  subroutine per_row()
    integer :: j
    real(rp) :: pr(ny)
    do j = 1, ny
      pr(j) = sum(hc(j)*(u(1:nxl,j,1:nzl)*ru(1:nxl,j,1:nzl) + w(1:nxl,j,1:nzl)*rw(1:nxl,j,1:nzl)))
      if (j < ny) pr(j) = pr(j) + sum(hf(j)*v(1:nxl,j,1:nzl)*rv(1:nxl,j,1:nzl))
    end do
    write(*,'(a,6es10.2)') '   rows 1-6   :', pr(1:6)
    write(*,'(a,6es10.2)') '   rows mid   :', pr(ny/2-2:ny/2+3)
    write(*,'(a,6es10.2)') '   rows ny-5..:', pr(ny-5:ny)
    write(*,'(a,es10.2)')  '   sum rows 7..ny-6:', sum(pr(7:ny-6))
  end subroutine per_row
  subroutine energy_production(prod, sabs)
    real(rp), intent(out) :: prod, sabs
    integer :: i, j, k
    prod = 0; sabs = 0
    !$acc parallel loop collapse(3) default(present) reduction(+:prod,sabs)
    do k = 1, nzl
      do j = 1, ny
        do i = 1, nxl
          prod = prod + hc(j)*(u(i,j,k)*ru(i,j,k) + w(i,j,k)*rw(i,j,k))
          sabs = sabs + hc(j)*(abs(u(i,j,k)*ru(i,j,k)) + abs(w(i,j,k)*rw(i,j,k)))
          if (j < ny) then
            prod = prod + hf(j)*v(i,j,k)*rv(i,j,k)
            sabs = sabs + hf(j)*abs(v(i,j,k)*rv(i,j,k))
          end if
        end do
      end do
    end do
  end subroutine energy_production
end program test_energy
