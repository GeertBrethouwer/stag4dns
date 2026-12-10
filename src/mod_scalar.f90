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
  use mod_param, only: zmarch, kchunk
  implicit none
  private
  public :: update_bcs_s, scalar_rhs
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
  ! N = -div(u s) + kappa*(Lx + Lz + yvis*Ly)(s) + qc + qu*u
!   mode 0: rs = N  (yvis = 1: wall-normal diffusion explicit)
!   mode 1 (theta method, yvis = 0), explicit part of the substage fused into the same kernel:
!     rs  <- s + gdt*N + zdt*rso + cexp*(Ly s)_interior + ctot*(wall terms),  rso <- N
!   followed by helmholtz_oop(rs -> s, tab, cimp); cexp = (1-theta) beta dt kappa, ctot = beta dt kappa
!   (wall data are known at both levels). In mode 0 rso is not referenced (rs may be passed for it).
  subroutine scalar_rhs(mode, u, v, w, s, rs, rso, hc, tab, tabbc, dx, dz, kappa, qc, qu, vb, vt, yvis, &
                        gdt, zdt, cexp, ctot)
    integer,  intent(in) :: mode
    real(rp), intent(in), dimension(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng) :: u, v, w, s
    real(rp), intent(inout), dimension(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng) :: rs, rso
    real(rp), intent(in) :: hc(jlo:jhi), tab(-nbmax:nbmax,1:ny), tabbc(2,1:ny)
    real(rp), intent(in) :: dx, dz, kappa, qc, qu, vb, vt, yvis, gdt, zdt, cexp, ctot
    integer  :: i, j, k, m, nxl_, nzl_, ny_
    real(rp) :: idx, idz, idx2, idz2, cx, cy, cz, vl, lap, uc, rn, a
    integer  :: kb, kc, nkb
    logical  :: fused
    fused = (mode == 1)
    nxl_ = nxl; nzl_ = nzl; ny_ = ny
    kc = max(kchunk, 1); nkb = (nzl_ + kc - 1)/kc
    idx = 1/dx; idz = 1/dz; idx2 = idx**2; idz2 = idz**2
    ! loop order: zmarch (see mod_rhs); the loop body is in scal_rhs.inc
    if (kchunk > 1) then
      ! each thread steps through kchunk consecutive z points
      !$acc parallel loop gang vector collapse(3) default(present) private(cx,cy,cz,vl,lap,uc,rn,a)
      do kb = 1, nkb
        do j = 1, ny_
          do i = 1, nxl_
            !$acc loop seq
            do k = (kb-1)*kc+1, min(kb*kc, nzl_)
#include "scal_rhs.inc"
            end do
          end do
        end do
      end do
    else if (zmarch) then
      !$acc parallel loop gang vector collapse(2) default(present) private(cx,cy,cz,vl,lap,uc,rn,a)
      do j = 1, ny_
        do i = 1, nxl_
          !$acc loop seq
          do k = 1, nzl_
#include "scal_rhs.inc"
          end do
        end do
      end do
    else
      !$acc parallel loop gang vector collapse(3) default(present) private(cx,cy,cz,vl,lap,uc,rn,a)
      do k = 1, nzl_
        do j = 1, ny_
          do i = 1, nxl_
#include "scal_rhs.inc"
          end do
        end do
      end do
    end if
  end subroutine scalar_rhs
end module mod_scalar
