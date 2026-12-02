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
  public :: compute_dt, bulk_velocity, kinetic_energy, perturbation_energy, max_divergence, plane_profiles, nprof
  integer, parameter :: nprof = 7   ! <u>,<v>,<w>,<uu>,<vv>,<ww>,<uv>
contains
  !
  ! convective limit: cfl / max(|u|/dx + |v|/dy + |w|/dz)
  ! viscous limit   : 2.5 / (nu * spectral-radius bound of the 4th-order Laplacian)
  !                   (x,z parts only when the wall-normal term is implicit)
  subroutine compute_dt(u, v, w, hc, hf, dx, dz, nu, lam_y_max, cfl, implicit_y, dt_conv, dt_visc)
    real(rp), intent(in), dimension(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng) :: u, v, w
    real(rp), intent(in)  :: hc(jlo:jhi), hf(jlo:jhi), dx, dz, nu, lam_y_max, cfl
    logical,  intent(in)  :: implicit_y
    real(rp), intent(out) :: dt_conv, dt_visc
    real(rp) :: smax, gmax, s, idx, idz
    integer  :: i, j, k, ierr, nxl_, nzl_, ny_
    nxl_ = nxl; nzl_ = nzl; ny_ = ny
    idx = 1/dx; idz = 1/dz
    smax = 0._rp
    !$acc parallel loop collapse(3) default(present) reduction(max:smax) private(s)
    do k = 1, nzl_
      do j = 1, ny_
        do i = 1, nxl_
          s = abs(u(i,j,k))*idx + abs(w(i,j,k))*idz &
            + 0.5_rp*(abs(v(i,j,k))+abs(v(i,j-1,k)))/hc(j)
          smax = max(smax, s)
        end do
      end do
    end do
    call MPI_Allreduce(smax, gmax, 1, MPI_DOUBLE_PRECISION, MPI_MAX, comm_cart, ierr)
    dt_conv = cfl/max(gmax, 1.e-30_rp)
    s = nu*(-l0 + 2*(l1 - l2 + l3))*(idx**2 + idz**2)
    if (.not. implicit_y) s = s + nu*lam_y_max   ! y-diffusion limit only if explicit
    dt_visc = 2.5_rp/max(s, 1.e-30_rp)
  end subroutine compute_dt
  !
  ! volume-averaged streamwise velocity
  function bulk_velocity(u, hc) result(ub)
    real(rp), intent(in) :: u(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng), hc(jlo:jhi)
    real(rp) :: ub, s, g, vol
    integer  :: i, j, k, ierr, nxl_, nzl_, ny_
    nxl_ = nxl; nzl_ = nzl; ny_ = ny
    s = 0._rp
    !$acc parallel loop collapse(3) default(present) reduction(+:s)
    do k = 1, nzl_
      do j = 1, ny_
        do i = 1, nxl_
          s = s + u(i,j,k)*hc(j)
        end do
      end do
    end do
    call MPI_Allreduce(s, g, 1, MPI_DOUBLE_PRECISION, MPI_SUM, comm_cart, ierr)
    vol = 0._rp
    do j = 1, ny
      vol = vol + hc(j)
    end do
    ub = g/(vol*real(nx,rp)*real(nz,rp))
  end function bulk_velocity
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
  function max_divergence(d) result(dm)
    real(rp), intent(in) :: d(nxl, ny, nzl)
    real(rp) :: dm, s
    integer  :: i, j, k, ierr, nxl_, nzl_, ny_
    nxl_ = nxl; nzl_ = nzl; ny_ = ny
    s = 0._rp
    !$acc parallel loop collapse(3) default(present) reduction(max:s)
    do k = 1, nzl_
      do j = 1, ny_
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
