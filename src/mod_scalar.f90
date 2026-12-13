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
  use mod_param, only: zmarch, kchunk, scal_cuf
#ifdef _CUF
  use mod_cuf, only: scal_cuf_run
  use mod_rhs, only: copy3, max_diff
#endif
  implicit none
  private
  public :: update_bcs_s, bc_ghost_s, scalar_rhs
  ! scal_cuf: the result of the CUDA kernel is compared once per mode (first call) with that of the OpenACC
  ! code; if they differ, the OpenACC kernel is used from then on (see check_scuf)
  logical :: scuf_checked(0:1) = .false., scuf_ref = .false.
  real(rp), allocatable :: scuf_rs(:,:,:), scuf_rso(:,:,:)
contains
  !
  subroutine update_bcs_s(s, bcb, bct, vb, vt, yc)
    real(rp), intent(inout) :: s(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    character(len=1), intent(in) :: bcb, bct
    real(rp), intent(in) :: vb, vt, yc(jlo:jhi)
    call tic('bc:halo_xz'); call halo_xz(s); call toc('bc:halo_xz')
    call tic('bc:ghost_y'); call bc_ghost_s(s, bcb, bct, vb, vt, yc); call toc('bc:ghost_y')
  end subroutine update_bcs_s
  !
  ! y ghost rows of a scalar (after its x/z halo exchange: the halo columns included)
  subroutine bc_ghost_s(s, bcb, bct, vb, vt, yc)
    real(rp), intent(inout) :: s(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    character(len=1), intent(in) :: bcb, bct
    real(rp), intent(in) :: vb, vt, yc(jlo:jhi)
    integer :: i, k, m, n
    logical :: nb, nt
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
  end subroutine bc_ghost_s
  !
  ! N = -div(u s) + kappa*(Lx + Lz + yvis*Ly)(s) + qc + qu*u
!   mode 0: rs = N  (yvis = 1: wall-normal diffusion explicit)
!   mode 1 (theta method, yvis = 0), explicit part of the substage fused into the same kernel:
!     rs  <- s + gdt*N + zdt*rso + cexp*(Ly s)_interior + ctot*(wall terms),  rso <- N
!   followed by helmholtz_oop(rs -> s, tab, cimp); cexp = (1-theta) beta dt kappa, ctot = beta dt kappa
!   (wall data are known at both levels). In mode 0 rso is not referenced (rs may be passed for it).
  recursive subroutine scalar_rhs(mode, u, v, w, s, rs, rso, hc, tab, tabbc, dx, dz, kappa, qc, qu, vb, vt, yvis, &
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
    if (scal_cuf .and. .not. scuf_ref) then
#ifdef _CUF
      ! CUDA Fortran kernel of mod_cuf (shared-memory tiling; test). First call: reference result
      ! of the OpenACC code (this routine) into scuf_rs/scuf_rso, compared with the CUDA result.
      if (.not. scuf_checked(mode)) then
        allocate(scuf_rs, mold=rs); allocate(scuf_rso, mold=rs)
        !$acc enter data create(scuf_rs, scuf_rso)
        call copy3(rso, scuf_rso)
        scuf_ref = .true.
        call scalar_rhs(mode, u, v, w, s, scuf_rs, scuf_rso, hc, tab, tabbc, dx, dz, kappa, qc, qu, vb, vt, &
                        yvis, gdt, zdt, cexp, ctot)
        scuf_ref = .false.
      end if
      !$acc host_data use_device(u, v, w, s, rs, rso, hc, tab, tabbc)
      call scal_cuf_run(u, v, w, s, rs, rso, hc, tab, tabbc, nxl_, ny_, nzl_, jlo, jhi, kchunk, mode, &
                        idx, idz, idx2, idz2, kappa, qc, qu, vb, vt, yvis, gdt, zdt, cexp, ctot)
      !$acc end host_data
      if (.not. scuf_checked(mode)) call check_scuf(mode, rs, rso)
#endif
      return
    end if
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
#ifdef _CUF
  !
  ! scal_cuf, first call of each mode: result of the CUDA kernel (rs, and rso in the fused mode 1) against
  ! the OpenACC reference; max |difference| and max |value| over all ranks to standard output. Any
  ! difference (the kernel is bit-identical): the reference result is kept and scal_cuf switched off.
  subroutine check_scuf(mode, rs, rso)
    integer,  intent(in) :: mode
    real(rp), intent(inout), dimension(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng) :: rs, rso
    real(rp) :: d1, m1, d2, m2
    scuf_checked(mode) = .true.
    call max_diff(rs, scuf_rs, d1, m1, global=.true.)
    d2 = 0; m2 = 0
    if (mode == 1) call max_diff(rso, scuf_rso, d2, m2, global=.true.)     ! (mode 0: rso may be rs)
    if (myid == 0) then
      write(*,'(a,i0,a,es10.3,a,es10.3)') ' scal_cuf check (all ranks, mode ', mode, '): rs:  max |CUDA - OpenACC| =', &
        d1, ', max |rs| =', m1
      if (mode == 1) write(*,'(a,es10.3,a,es10.3)') '                                  rso: max |CUDA - OpenACC| =', &
        d2, ', max |rso| =', m2
    end if
    if (d1 > 0 .or. d2 > 0) then
      call copy3(scuf_rs, rs)
      if (mode == 1) call copy3(scuf_rso, rso)
      scal_cuf = .false.
      if (myid == 0) write(*,'(a)') ' WARNING: scal_cuf: the CUDA kernel differs from the OpenACC kernel; '// &
        'the OpenACC result is used, and the OpenACC kernel from now on'
    end if
    !$acc exit data delete(scuf_rs, scuf_rso)
    deallocate(scuf_rs, scuf_rso)
  end subroutine check_scuf
#endif
end module mod_scalar
