!-----------------------------------------------------------------------
! stag4dns -- scalars s_n at cell centres (n = 1..nscal)
!
!   ds/dt + d(u_j s)/dx_j = kappa Lap(s) + Q_c + Q_u u/ubulk,  kappa = 1/(Re Pr)
!
! Convection: 4th-order divergence form (Morinishi-type 9/8 d1 - 1/8 d3
! split): the staggered face velocities are the fluxing velocities at
! +-1/2 and +-3/2, the transported values 2-point averages over +-1/2 and
! +-3/2.  With the exactly projected 4th-order continuity the scalar
! variance  sum h s^2  is conserved discretely (interior).  In y the
! Jacobian form is used (divide by the cell metric hc).
! Diffusion: 4th-order D4*G4 operators; in y a per-scalar table built
! for the wall types: 'D' (value) or 'N' (gradient ds/dy) at each wall.
! Ghost cells for convection: odd reflection about the wall value ('D'),
! linear extrapolation with the wall gradient ('N').
!-----------------------------------------------------------------------
module mod_scalar
  use mpi
  use mod_types
  use mod_decomp
  use mod_timer
  implicit none
  private
  public :: update_bcs_s, scalar_rhs, theta_rhs_s
contains
  !
  subroutine update_bcs_s(s, bcb, bct, vb, vt, yc)
    real(rp), intent(inout) :: s(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    character(len=1), intent(in) :: bcb, bct
    real(rp), intent(in) :: vb, vt, yc(jlo:jhi)
    integer :: i, k, m, n
    logical :: nb, nt
    call tic('bc:halo_xz'); call halo_xz(s); call toc('bc:halo_xz')
    call tic('bc:ghost_y')
    n = ny; nb = (bcb == 'N'); nt = (bct == 'N')
    !$acc parallel loop collapse(2) default(present)
    do k = 1-ng, nzl+ng
      do i = 1-ng, nxl+ng
        !$acc loop seq
        do m = 1, ngy
          if (nb) then
            s(i,1-m,k) = s(i,m,k) - vb*(yc(m) - yc(1-m))
          else
            s(i,1-m,k) = 2*vb - s(i,m,k)
          end if
          if (nt) then
            s(i,n+m,k) = s(i,n+1-m,k) + vt*(yc(n+m) - yc(n+1-m))
          else
            s(i,n+m,k) = 2*vt - s(i,n+1-m,k)
          end if
        end do
      end do
    end do
    call toc('bc:ghost_y')
  end subroutine update_bcs_s
  !
  ! rs = -div(u s) + kappa*(Lx + Lz + yvis*Ly)(s) + qc + qu*u
  ! (yvis = 1: wall-normal diffusion explicit; 0: treated by theta_rhs_s/helmholtz_y)
  subroutine scalar_rhs(u, v, w, s, rs, hc, tab, tabbc, dx, dz, kappa, qc, qu, vb, vt, yvis)
    real(rp), intent(in), dimension(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng) :: u, v, w, s
    real(rp), intent(out) :: rs(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    real(rp), intent(in) :: hc(jlo:jhi), tab(-nbmax:nbmax,1:ny), tabbc(2,1:ny)
    real(rp), intent(in) :: dx, dz, kappa, qc, qu, vb, vt, yvis
    integer  :: i, j, k, m, nxl_, nzl_, ny_
    real(rp) :: idx, idz, idx2, idz2, cx, cy, cz, vl, lap, uc
    nxl_ = nxl; nzl_ = nzl; ny_ = ny
    idx = 1/dx; idz = 1/dz; idx2 = idx**2; idz2 = idz**2
    ! each thread steps through z (the planes of the stencil stay in the caches)
    !$acc parallel loop gang vector collapse(2) default(present) private(cx, cy, cz, vl, lap, uc)
    do j = 1, ny_
      do i = 1, nxl_
        !$acc loop seq
        do k = 1, nzl_
          ! s at the centre i: fluxing u at faces i (+1/2), i-1 (-1/2), i+1 (+3/2), i-2 (-3/2)
          cx = a1*(u(i,j,k)*(s(i,j,k)+s(i+1,j,k)) - u(i-1,j,k)*(s(i-1,j,k)+s(i,j,k))) &
             - a3*(u(i+1,j,k)*(s(i,j,k)+s(i+3,j,k)) - u(i-2,j,k)*(s(i-3,j,k)+s(i,j,k)))
          cy = a1*(v(i,j,k)*(s(i,j,k)+s(i,j+1,k)) - v(i,j-1,k)*(s(i,j-1,k)+s(i,j,k))) &
             - a3*(v(i,j+1,k)*(s(i,j,k)+s(i,j+3,k)) - v(i,j-2,k)*(s(i,j-3,k)+s(i,j,k)))
          cz = a1*(w(i,j,k)*(s(i,j,k)+s(i,j,k+1)) - w(i,j,k-1)*(s(i,j,k-1)+s(i,j,k))) &
             - a3*(w(i,j,k+1)*(s(i,j,k)+s(i,j,k+3)) - w(i,j,k-2)*(s(i,j,k-3)+s(i,j,k)))
          vl = tabbc(1,j)*vb + tabbc(2,j)*vt
          !$acc loop seq
          do m = -nbmax, nbmax
            vl = vl + tab(m,j)*s(i,j+m,k)
          end do
          lap = (l0*s(i,j,k) + l1*(s(i+1,j,k)+s(i-1,j,k)) + l2*(s(i+2,j,k)+s(i-2,j,k)) &
                 + l3*(s(i+3,j,k)+s(i-3,j,k)))*idx2 &
              + (l0*s(i,j,k) + l1*(s(i,j,k+1)+s(i,j,k-1)) + l2*(s(i,j,k+2)+s(i,j,k-2)) &
                 + l3*(s(i,j,k+3)+s(i,j,k-3)))*idz2 + yvis*vl
          uc = b1*(u(i-1,j,k)+u(i,j,k)) - b3*(u(i-2,j,k)+u(i+1,j,k))     ! u at the cell centre
          rs(i,j,k) = -0.5_rp*(cx*idx + cy/hc(j) + cz*idz) + kappa*lap + qc + qu*uc
        end do
      end do
    end do
  end subroutine scalar_rhs
  !
  ! explicit part of a theta-method substage (in place), followed by helmholtz_y(s, tab, .., cimp):
  !   s <- s + gdt*rs + zdt*rso + cexp*(Ly s)_interior + ctot*(wall terms),  rso <- rs
  ! cexp = (1-theta) beta dt kappa, ctot = beta dt kappa (wall data are known at both levels)
  subroutine theta_rhs_s(s, rs, rso, tab, tabbc, gdt, zdt, cexp, ctot, vb, vt)
    real(rp), intent(inout) :: s(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng), rso(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    real(rp), intent(in) :: rs(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    real(rp), intent(in) :: tab(-nbmax:nbmax,1:ny), tabbc(2,1:ny), gdt, zdt, cexp, ctot, vb, vt
    integer  :: i, j, k, m, nxl_, nzl_, ny_
    real(rp) :: a
    nxl_ = nxl; nzl_ = nzl; ny_ = ny
    !$acc parallel loop collapse(3) default(present) private(a)
    do k = 1, nzl_
      do j = 1, ny_
        do i = 1, nxl_
          a = 0._rp
          !$acc loop seq
          do m = -nbmax, nbmax
            a = a + tab(m,j)*s(i,j+m,k)
          end do
          rso(i,j,k) = gdt*rs(i,j,k) + zdt*rso(i,j,k) + cexp*a + ctot*(tabbc(1,j)*vb + tabbc(2,j)*vt)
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
  end subroutine theta_rhs_s
end module mod_scalar
