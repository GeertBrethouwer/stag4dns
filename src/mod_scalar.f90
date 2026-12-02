!-----------------------------------------------------------------------
! stag4dns -- passive scalar theta at cell centres
!
!   d(theta)/dt + d(u_j theta)/dx_j = kappa Lap(theta) + Q
!
! Convection: 4th-order divergence form (Morinishi-type 9/8 d1 - 1/8 d3
! split).  The staggered face velocities are the fluxing velocities at
! +-1/2 and +-3/2, and the transported values are 2-point averages over
! +-1/2 and +-3/2.  With the exactly projected 4th-order continuity the
! scalar variance  sum h*theta^2  is conserved discretely (interior).
! In y the Jacobian form is used (divide by the cell metric hc).
! Diffusion: same 4th-order D4*G4 operators as the momentum equations
! (lyu table in y with Dirichlet wall values theta_bot, theta_top).
! Ghost cells: odd reflection about the wall value.
!-----------------------------------------------------------------------
module mod_scalar
  use mpi
  use mod_types
  use mod_decomp
  use mod_timer
  implicit none
  private
  public :: update_bcs_s, scalar_rhs, cn_rhs_s, scalar_profiles, scalar_variance, nprof_s
  integer, parameter :: nprof_s = 5   ! <s>, <ss>, <vs>, <us>, <ws>
contains
  !
  subroutine update_bcs_s(s, sb, st)
    real(rp), intent(inout) :: s(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    real(rp), intent(in) :: sb, st
    integer :: i, k, m, n
    call tic('bc:halo_xz'); call halo_xz(s); call toc('bc:halo_xz')
    call tic('bc:ghost_y')
    n = ny
    !$acc parallel loop collapse(2) default(present)
    do k = 1-ng, nzl+ng
      do i = 1-ng, nxl+ng
        !$acc loop seq
        do m = 1, ngy
          s(i,1-m,k) = 2*sb - s(i,m,k)
          s(i,n+m,k) = 2*st - s(i,n+1-m,k)
        end do
      end do
    end do
    call toc('bc:ghost_y')
  end subroutine update_bcs_s
  !
  ! rs = -div(u theta) + kappa*(Lx + Lz + yvis*Ly)(theta) + q
  subroutine scalar_rhs(u, v, w, s, rs, hc, lyu, lyu_bc, dx, dz, kappa, q, sb, st, yvis)
    real(rp), intent(in), dimension(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng) :: u, v, w, s
    real(rp), intent(out) :: rs(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    real(rp), intent(in) :: hc(jlo:jhi), lyu(-nbmax:nbmax,1:ny), lyu_bc(2,1:ny)
    real(rp), intent(in) :: dx, dz, kappa, q, sb, st, yvis
    integer  :: i, j, k, m, nxl_, nzl_, ny_
    real(rp) :: idx, idz, idx2, idz2, cx, cy, cz, vl, lap
    nxl_ = nxl; nzl_ = nzl; ny_ = ny
    idx = 1/dx; idz = 1/dz; idx2 = idx**2; idz2 = idz**2
    !$acc parallel loop collapse(3) default(present) private(cx, cy, cz, vl, lap)
    do k = 1, nzl_
      do j = 1, ny_
        do i = 1, nxl_
          ! s at the centre i: fluxing u at faces i (+1/2), i-1 (-1/2), i+1 (+3/2), i-2 (-3/2)
          cx = a1*(u(i,j,k)*(s(i,j,k)+s(i+1,j,k)) - u(i-1,j,k)*(s(i-1,j,k)+s(i,j,k))) &
             - a3*(u(i+1,j,k)*(s(i,j,k)+s(i+3,j,k)) - u(i-2,j,k)*(s(i-3,j,k)+s(i,j,k)))
          cy = a1*(v(i,j,k)*(s(i,j,k)+s(i,j+1,k)) - v(i,j-1,k)*(s(i,j-1,k)+s(i,j,k))) &
             - a3*(v(i,j+1,k)*(s(i,j,k)+s(i,j+3,k)) - v(i,j-2,k)*(s(i,j-3,k)+s(i,j,k)))
          cz = a1*(w(i,j,k)*(s(i,j,k)+s(i,j,k+1)) - w(i,j,k-1)*(s(i,j,k-1)+s(i,j,k))) &
             - a3*(w(i,j,k+1)*(s(i,j,k)+s(i,j,k+3)) - w(i,j,k-2)*(s(i,j,k-3)+s(i,j,k)))
          vl = lyu_bc(1,j)*sb + lyu_bc(2,j)*st
          !$acc loop seq
          do m = -nbmax, nbmax
            vl = vl + lyu(m,j)*s(i,j+m,k)
          end do
          lap = (l0*s(i,j,k) + l1*(s(i+1,j,k)+s(i-1,j,k)) + l2*(s(i+2,j,k)+s(i-2,j,k)) &
                 + l3*(s(i+3,j,k)+s(i-3,j,k)))*idx2 &
              + (l0*s(i,j,k) + l1*(s(i,j,k+1)+s(i,j,k-1)) + l2*(s(i,j,k+2)+s(i,j,k-2)) &
                 + l3*(s(i,j,k+3)+s(i,j,k-3)))*idz2 + yvis*vl
          rs(i,j,k) = -0.5_rp*(cx*idx + cy/hc(j) + cz*idz) + kappa*lap + q
        end do
      end do
    end do
  end subroutine scalar_rhs
  !
  ! explicit part of the Crank-Nicolson substage for the scalar (in place):
  !   s <- s + gdt*rs + zdt*rso + c*(Ly s + 2 b),  rso <- rs
  ! followed by helmholtz_y(s, lyu, ..., c) in the caller
  subroutine cn_rhs_s(s, rs, rso, lyu, lyu_bc, gdt, zdt, c, sb, st)
    real(rp), intent(inout) :: s(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng), rso(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    real(rp), intent(in) :: rs(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    real(rp), intent(in) :: lyu(-nbmax:nbmax,1:ny), lyu_bc(2,1:ny), gdt, zdt, c, sb, st
    integer  :: i, j, k, m, nxl_, nzl_, ny_
    real(rp) :: a
    nxl_ = nxl; nzl_ = nzl; ny_ = ny
    !$acc parallel loop collapse(3) default(present) private(a)
    do k = 1, nzl_
      do j = 1, ny_
        do i = 1, nxl_
          a = 2*(lyu_bc(1,j)*sb + lyu_bc(2,j)*st)
          !$acc loop seq
          do m = -nbmax, nbmax
            a = a + lyu(m,j)*s(i,j+m,k)
          end do
          rso(i,j,k) = gdt*rs(i,j,k) + zdt*rso(i,j,k) + c*a
        end do
      end do
    end do
    !$acc parallel loop collapse(3) default(present)
    do k = 1, nzl_
      do j = 1, ny_
        do i = 1, nxl_
          s(i,j,k) = s(i,j,k) + rso(i,j,k)
          rso(i,j,k) = rs(i,j,k)
        end do
      end do
    end do
  end subroutine cn_rhs_s
  !
  ! plane averages at cell centres: <s>, <ss>, <vs>, <us>, <ws>
  subroutine scalar_profiles(u, v, w, s, prof)
    real(rp), intent(in), dimension(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng) :: u, v, w, s
    real(rp), intent(out) :: prof(ny, nprof_s)
    real(rp) :: loc(ny, nprof_s), s1, s2, s3, s4, s5
    integer  :: i, j, k, ierr, nxl_, nzl_, ny_
    nxl_ = nxl; nzl_ = nzl; ny_ = ny
    !$acc data create(loc)
    !$acc parallel loop gang default(present) private(s1,s2,s3,s4,s5)
    do j = 1, ny_
      s1 = 0; s2 = 0; s3 = 0; s4 = 0; s5 = 0
      !$acc loop vector collapse(2) reduction(+:s1,s2,s3,s4,s5)
      do k = 1, nzl_
        do i = 1, nxl_
          s1 = s1 + s(i,j,k)
          s2 = s2 + s(i,j,k)**2
          s3 = s3 + 0.5_rp*(v(i,j,k)+v(i,j-1,k))*s(i,j,k)
          s4 = s4 + 0.5_rp*(u(i,j,k)+u(i-1,j,k))*s(i,j,k)
          s5 = s5 + 0.5_rp*(w(i,j,k)+w(i,j,k-1))*s(i,j,k)
        end do
      end do
      loc(j,1) = s1; loc(j,2) = s2; loc(j,3) = s3; loc(j,4) = s4; loc(j,5) = s5
    end do
    !$acc update self(loc)
    !$acc end data
    call MPI_Allreduce(loc, prof, ny*nprof_s, MPI_DOUBLE_PRECISION, MPI_SUM, comm_cart, ierr)
    prof = prof/(real(nx,rp)*real(nz,rp))
  end subroutine scalar_profiles
  !
  ! 0.5 < (s - <s>)^2 >  (volume average, metric weighted)
  function scalar_variance(s, hc, prof) result(e)
    real(rp), intent(in) :: s(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng), hc(jlo:jhi), prof(ny, nprof_s)
    real(rp) :: e, g, vol, sm(ny), a
    integer  :: i, j, k, ierr, nxl_, nzl_, ny_
    nxl_ = nxl; nzl_ = nzl; ny_ = ny
    sm = prof(:,1)
    a = 0._rp
    !$acc data copyin(sm)
    !$acc parallel loop collapse(3) default(present) reduction(+:a)
    do k = 1, nzl_
      do j = 1, ny_
        do i = 1, nxl_
          a = a + hc(j)*(s(i,j,k)-sm(j))**2
        end do
      end do
    end do
    !$acc end data
    call MPI_Allreduce(a, g, 1, MPI_DOUBLE_PRECISION, MPI_SUM, comm_cart, ierr)
    vol = 0._rp
    do j = 1, ny
      vol = vol + hc(j)
    end do
    e = 0.5_rp*g/(vol*real(nx,rp)*real(nz,rp))
  end function scalar_variance
end module mod_scalar
