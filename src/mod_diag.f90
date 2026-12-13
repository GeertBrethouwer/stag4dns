!-----------------------------------------------------------------------
! stag4dns -- diagnostics: time step, bulk velocity, energy, divergence,
!            plane-averaged profiles (statistics)
!-----------------------------------------------------------------------
module mod_diag
  use mpi
  use mod_types
  use mod_decomp
  implicit none
  private
  public :: conv_rate, bulk_velocity, bulk_from_sum, kinetic_energy, perturbation_energy, max_divergence, plane_profiles, nprof, &
            mode_energy, grad_max, mean_profile, kconv
  integer, parameter :: nprof = 7   ! <u>,<v>,<w>,<uu>,<vv>,<ww>,<uv>
  ! largest modified wavenumber (times the grid spacing) of the 4th-order convection operator:
  ! (9/8) sin(th) - (1/24) sin(3 th) at th = pi/2  ->  |lambda| dt = kconv*dt*sum|u_i|/d_i
  real(rp), parameter :: kconv = 7._rp/6._rp
  ! conv_rate: maximum of each (j,k) row (device), reduced in a second, small kernel
  real(rp), allocatable :: crow(:,:)
contains
  !
  ! max over the grid of |u|/dx + |v|/dy + |w|/dz (the advective time-step limit is
  ! dt = cfl/(kconv*conv_rate): cfl is |lambda dt| on the imaginary axis, as in HiCHAN)
  function conv_rate(u, v, w, hc, dx, dz) result(gmax)
    real(rp), intent(in), dimension(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng) :: u, v, w
    real(rp), intent(in)  :: hc(jlo:jhi), dx, dz
    real(rp) :: gmax, smax, s, idx, idz, h
    integer  :: i, j, k, ierr, nxl_, nzl_, ny_
    nxl_ = nxl; nzl_ = nzl; ny_ = ny
    idx = 1/dx; idz = 1/dz
    if (.not. allocated(crow)) then
      allocate(crow(ny_, nzl_))
      !$acc enter data create(crow)
    end if
    ! maximum of each row (one gang per (j,k), vector reduction only): a gang reduction over the
    ! ny*nzl rows (more than 65535 gangs) left the GPU idle for about the kernel time afterwards
    !$acc parallel loop gang collapse(2) default(present) private(h, smax)
    do k = 1, nzl_
      do j = 1, ny_
        h = hc(j)
        smax = 0._rp
        !$acc loop vector private(s) reduction(max:smax)
        do i = 1, nxl_
          s = abs(u(i,j,k))*idx + abs(w(i,j,k))*idz &
            + 0.5_rp*(abs(v(i,j,k))+abs(v(i,j-1,k)))/h
          smax = max(smax, s)
        end do
        crow(j,k) = smax
      end do
    end do
    smax = 0._rp
    !$acc parallel loop collapse(2) default(present) reduction(max:smax)
    do k = 1, nzl_
      do j = 1, ny_
        smax = max(smax, crow(j,k))
      end do
    end do
    call MPI_Allreduce(smax, gmax, 1, MPI_DOUBLE_PRECISION, MPI_MAX, comm_cart, ierr)
  end function conv_rate
  !
  ! max |grad s| (2nd-order differences; for the buoyancy time-step limit)
  function grad_max(s, hf, dx, dz) result(gmax)
    real(rp), intent(in) :: s(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng), hf(jlo:jhi), dx, dz
    real(rp) :: gmax, smax, g
    integer  :: i, j, k, ierr, nxl_, nzl_, ny_
    nxl_ = nxl; nzl_ = nzl; ny_ = ny
    smax = 0._rp
    !$acc parallel loop collapse(3) default(present) reduction(max:smax) private(g)
    do k = 1, nzl_
      do j = 1, ny_
        do i = 1, nxl_
          g = sqrt(((s(i+1,j,k)-s(i,j,k))/dx)**2 + ((s(i,j+1,k)-s(i,j,k))/hf(j))**2 + &
                   ((s(i,j,k+1)-s(i,j,k))/dz)**2)
          smax = max(smax, g)
        end do
      end do
    end do
    call MPI_Allreduce(smax, gmax, 1, MPI_DOUBLE_PRECISION, MPI_MAX, comm_cart, ierr)
  end function grad_max
  !
  ! volume-averaged streamwise velocity
  function bulk_velocity(u, hc) result(ub)
    real(rp), intent(in) :: u(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng), hc(jlo:jhi)
    real(rp) :: ub, s, h
    integer  :: i, j, k, nxl_, nzl_, ny_
    nxl_ = nxl; nzl_ = nzl; ny_ = ny
    s = 0._rp
    ! gang over (k, j), vector over i (a reduction over collapse(3) is capped at 65535 gangs)
    !$acc parallel loop gang collapse(2) default(present) private(h) reduction(+:s)
    do k = 1, nzl_
      do j = 1, ny_
        h = hc(j)
        !$acc loop vector reduction(+:s)
        do i = 1, nxl_
          s = s + u(i,j,k)*h
        end do
      end do
    end do
    ub = bulk_from_sum(s, hc)
  end function bulk_velocity
  !
  ! bulk velocity from the local sums of u*hc of the ranks
  function bulk_from_sum(s, hc) result(ub)
    real(rp), intent(in) :: s, hc(jlo:jhi)
    real(rp) :: ub, g, vol
    integer  :: j, ierr
    call MPI_Allreduce(s, g, 1, MPI_DOUBLE_PRECISION, MPI_SUM, comm_cart, ierr)
    vol = 0._rp
    do j = 1, ny
      vol = vol + hc(j)
    end do
    ub = g/(vol*real(nx,rp)*real(nz,rp))
  end function bulk_from_sum
  !
  ! 0.5 <u_i u_i> (volume average, metric weighted)
  function kinetic_energy(u, v, w, hc, hf) result(e)
    real(rp), intent(in), dimension(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng) :: u, v, w
    real(rp), intent(in) :: hc(jlo:jhi), hf(jlo:jhi)
    real(rp) :: e, s, g, vol
    integer  :: i, j, k, ierr, nxl_, nzl_, ny_
    nxl_ = nxl; nzl_ = nzl; ny_ = ny
    s = 0._rp
    !$acc parallel loop collapse(3) default(present) reduction(+:s)
    do k = 1, nzl_
      do j = 1, ny_
        do i = 1, nxl_
          s = s + hc(j)*(u(i,j,k)**2 + w(i,j,k)**2) + hf(j)*v(i,j,k)**2
        end do
      end do
    end do
    call MPI_Allreduce(s, g, 1, MPI_DOUBLE_PRECISION, MPI_SUM, comm_cart, ierr)
    vol = 0._rp
    do j = 1, ny
      vol = vol + hc(j)
    end do
    e = 0.5_rp*g/(vol*real(nx,rp)*real(nz,rp))
  end function kinetic_energy
  !
  ! 0.5 < (u-<u>)^2 + (v-<v>)^2 + (w-<w>)^2 >, <.> = x-z plane average
  function perturbation_energy(u, v, w, hc, hf, prof) result(e)
    real(rp), intent(in), dimension(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng) :: u, v, w
    real(rp), intent(in) :: hc(jlo:jhi), hf(jlo:jhi), prof(ny, nprof)
    real(rp) :: e, s, g, vol, um(ny), vm(ny), wm(ny)
    integer  :: i, j, k, ierr, nxl_, nzl_, ny_
    nxl_ = nxl; nzl_ = nzl; ny_ = ny
    um = prof(:,1); vm = prof(:,2); wm = prof(:,3)
    s = 0._rp
    !$acc data copyin(um, vm, wm)
    !$acc parallel loop collapse(3) default(present) reduction(+:s)
    do k = 1, nzl_
      do j = 1, ny_
        do i = 1, nxl_
          s = s + hc(j)*((u(i,j,k)-um(j))**2 + (w(i,j,k)-wm(j))**2) + hf(j)*(v(i,j,k)-vm(j))**2
        end do
      end do
    end do
    !$acc end data
    call MPI_Allreduce(s, g, 1, MPI_DOUBLE_PRECISION, MPI_SUM, comm_cart, ierr)
    vol = 0._rp
    do j = 1, ny
      vol = vol + hc(j)
    end do
    e = 0.5_rp*g/(vol*real(nx,rp)*real(nz,rp))
  end function perturbation_energy
  !
  ! energy of the Fourier mode (ikx, ikz) as in HiCHAN: integral over y of |c_u|^2+|c_v|^2+|c_w|^2,
  ! c = (1/(nx nz)) sum f exp(-i(kx x + kz z)) (the real field holds 2 Re[c exp(i(kx x + kz z))])
  function mode_energy(u, v, w, hc, hf, dx, dz, ikx, ikz) result(e)
    real(rp), intent(in), dimension(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng) :: u, v, w
    real(rp), intent(in) :: hc(jlo:jhi), hf(jlo:jhi), dx, dz
    integer,  intent(in) :: ikx, ikz
    real(rp) :: e, loc(ny,6), glob(ny,6), kx, kz, s1, s2, s3, s4, s5, s6, ph, x, z
    integer  :: i, j, k, ierr, nxl_, nzl_, ny_, io, ko
    nxl_ = nxl; nzl_ = nzl; ny_ = ny; io = ioff; ko = koff
    kx = 2*pi*ikx/(nx*dx); kz = 2*pi*ikz/(nz*dz)
    !$acc data create(loc)
    !$acc parallel loop gang default(present) private(s1,s2,s3,s4,s5,s6)
    do j = 1, ny_
      s1 = 0; s2 = 0; s3 = 0; s4 = 0; s5 = 0; s6 = 0
      !$acc loop vector collapse(2) reduction(+:s1,s2,s3,s4,s5,s6) private(ph, x, z)
      do k = 1, nzl_
        do i = 1, nxl_
          x = (io+i-0.5_rp)*dx; z = (ko+k-0.5_rp)*dz
          ph = kx*(x+0.5_rp*dx) + kz*z                 ! u: x-face
          s1 = s1 + u(i,j,k)*cos(ph); s2 = s2 - u(i,j,k)*sin(ph)
          ph = kx*x + kz*z                             ! v: centre in x and z
          s3 = s3 + v(i,j,k)*cos(ph); s4 = s4 - v(i,j,k)*sin(ph)
          ph = kx*x + kz*(z+0.5_rp*dz)                 ! w: z-face
          s5 = s5 + w(i,j,k)*cos(ph); s6 = s6 - w(i,j,k)*sin(ph)
        end do
      end do
      loc(j,1) = s1; loc(j,2) = s2; loc(j,3) = s3; loc(j,4) = s4; loc(j,5) = s5; loc(j,6) = s6
    end do
    !$acc update self(loc)
    !$acc end data
    call MPI_Allreduce(loc, glob, 6*ny, MPI_DOUBLE_PRECISION, MPI_SUM, comm_cart, ierr)
    glob = glob/(real(nx,rp)*real(nz,rp))
    e = 0._rp
    do j = 1, ny
      e = e + hc(j)*(glob(j,1)**2 + glob(j,2)**2 + glob(j,5)**2 + glob(j,6)**2)
      if (j < ny) e = e + hf(j)*(glob(j,3)**2 + glob(j,4)**2)
    end do
  end function mode_energy
  !
  ! plane average of a cell-centred field
  subroutine mean_profile(s, prof)
    real(rp), intent(in) :: s(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    real(rp), intent(out) :: prof(ny)
    real(rp) :: loc(ny), s1
    integer  :: i, j, k, ierr, nxl_, nzl_, ny_
    nxl_ = nxl; nzl_ = nzl; ny_ = ny
    !$acc data create(loc)
    !$acc parallel loop gang default(present) private(s1)
    do j = 1, ny_
      s1 = 0
      !$acc loop vector collapse(2) reduction(+:s1)
      do k = 1, nzl_
        do i = 1, nxl_
          s1 = s1 + s(i,j,k)
        end do
      end do
      loc(j) = s1
    end do
    !$acc update self(loc)
    !$acc end data
    call MPI_Allreduce(loc, prof, ny, MPI_DOUBLE_PRECISION, MPI_SUM, comm_cart, ierr)
    prof = prof/(real(nx,rp)*real(nz,rp))
  end subroutine mean_profile
  !
  function max_divergence(d) result(dm)
    real(rp), intent(in) :: d(nxl, ny, nzl)
    real(rp) :: dm, s
    integer  :: i, j, k, ierr, nxl_, nzl_, ny_
    nxl_ = nxl; nzl_ = nzl; ny_ = ny
    s = 0._rp
    !$acc parallel loop gang collapse(2) default(present) reduction(max:s)
    do k = 1, nzl_
      do j = 1, ny_
        !$acc loop vector reduction(max:s)
        do i = 1, nxl_
          s = max(s, abs(d(i,j,k)))
        end do
      end do
    end do
    call MPI_Allreduce(s, dm, 1, MPI_DOUBLE_PRECISION, MPI_MAX, comm_cart, ierr)
  end function max_divergence
  !
  ! x-z plane averages; prof(j,:) = <u>,<v>,<w>,<uu>,<vv>,<ww>,<uv>
  ! u,w,uu,ww,uv at cell centres j; v,vv at faces j (top face of cell j)
  subroutine plane_profiles(u, v, w, prof)
    real(rp), intent(in), dimension(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng) :: u, v, w
    real(rp), intent(out) :: prof(ny, nprof)
    real(rp) :: loc(ny, nprof), s1, s2, s3, s4, s5, s6, s7, uc, vc
    integer  :: i, j, k, ierr, nxl_, nzl_, ny_
    nxl_ = nxl; nzl_ = nzl; ny_ = ny
    !$acc data create(loc)
    !$acc parallel loop gang default(present) private(s1,s2,s3,s4,s5,s6,s7)
    do j = 1, ny_
      s1 = 0; s2 = 0; s3 = 0; s4 = 0; s5 = 0; s6 = 0; s7 = 0
      !$acc loop vector collapse(2) reduction(+:s1,s2,s3,s4,s5,s6,s7) private(uc,vc)
      do k = 1, nzl_
        do i = 1, nxl_
          s1 = s1 + u(i,j,k)
          s2 = s2 + v(i,j,k)
          s3 = s3 + w(i,j,k)
          s4 = s4 + u(i,j,k)**2
          s5 = s5 + v(i,j,k)**2
          s6 = s6 + w(i,j,k)**2
          uc = 0.5_rp*(u(i,j,k)+u(i-1,j,k))
          vc = 0.5_rp*(v(i,j,k)+v(i,j-1,k))
          s7 = s7 + uc*vc
        end do
      end do
      loc(j,1) = s1; loc(j,2) = s2; loc(j,3) = s3; loc(j,4) = s4
      loc(j,5) = s5; loc(j,6) = s6; loc(j,7) = s7
    end do
    !$acc update self(loc)
    !$acc end data
    call MPI_Allreduce(loc, prof, ny*nprof, MPI_DOUBLE_PRECISION, MPI_SUM, comm_cart, ierr)
    prof = prof/(real(nx,rp)*real(nz,rp))
  end subroutine plane_profiles
end module mod_diag
