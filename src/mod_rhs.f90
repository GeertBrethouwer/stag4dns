!-----------------------------------------------------------------------
! stag4dns -- spatial operators on the staggered grid
!
! Convection: Morinishi et al. (JCP 1998) 4th-order divergence form
!   C_i = 9/8 d1_j( U_j^(i) * u_i^(1,j) ) - 1/8 d3_j( U_j^(i) * u_i^(3,j) )
! with the fluxing velocity U_j^(i) = 4th-order interpolation of
! u_j along x_i.  Together with the exactly projected (4th-order)
! continuity this conserves kinetic energy discretely (no numerical
! dissipation): stable without upwinding or filtering.
! In y the Jacobian form is used: the x/z fluxes of the v-equation carry
! h*u, h*w, and every y-equation is divided by its local metric.
!
! Viscous terms: 4th-order D4*G4 Laplacian (7-point in x,z, banded
! tables in y with one-sided wall closures).  With yvis = 0 the
! wall-normal part is omitted (it is then integrated implicitly, see
! mod_implicit).
!
! momentum_rhs gives r = N (explicit scheme).  momentum_rhs_imp (implicit
! wall-normal viscous term) computes N in the same kernel and writes the
! right-hand side of the y-solve directly (RK update, explicit part of the
! theta-method and old pressure gradient of the incremental projection):
!   ru <- u + gdt*N + zdt*ruo + cexp*Ly u + ctot*b - pfac*grad(p),  ruo <- N
! so N never goes through memory (2 fields less per component).
! Loop order (&parallel): kchunk = n > 1 (default 16): each thread steps
! through n consecutive z points (z-neighbours reused from the caches with
! 150-240 registers); kchunk <= 1: zmarch = .false. one thread per grid point,
! zmarch = .true. each thread steps through all of z (200-240 registers).
! The loop bodies are in mom_[uvw].inc = convective part mom_[uvw]_c.inc + rest mom_[uvw]_v.inc.
! mom_split = .true. (&parallel): two kernels per component, the convective part (written into
! ru/rv/rw) and the rest (reads it back): about half the registers each, 2 words per point more traffic.
!-----------------------------------------------------------------------
module mod_rhs
  use mpi
  use mod_types
  use mod_decomp
  use mod_timer
  use mod_param, only: zmarch, kchunk, mom_split, mom_cuf, mom_cuf_eqs, proj_cuf, proj_cuf_ty, proj_cuf_div, &
                       mom_cuf_u2
#ifdef _CUF
  use mod_cuf, only: mom_u_cuf, mom_v_cuf, mom_w_cuf, div_cuf, corr_cuf
#endif
  implicit none
  private
  public :: update_bcs, bc_ghost_y, momentum_rhs, momentum_rhs_imp, divergence, correct_vel, add_halo_xz, add_buoyancy
  public :: proj_divergence, proj_correct
  public :: copy3, max_diff       ! also for the scal_cuf check of mod_scalar
  ! mom_cuf: the results of the CUDA kernels are compared once per mode (first call) with those of the
  ! OpenACC code; an equation whose results differ goes back to the OpenACC kernel (see check_cuf)
  logical :: cuf_checked(0:1) = .false., cuf_ref = .false.
  real(rp), allocatable, dimension(:,:,:) :: cuf_ru, cuf_rv, cuf_rw, cuf_ruo, cuf_rvo, cuf_rwo
  ! proj_cuf: divergence and velocity correction of the incremental projection by the CUDA kernels of
  ! mod_cuf; first call of each compared with the OpenACC code (falls back to it on any difference)
  logical :: pdiv_on = .true., pcor_on = .true., pdiv_checked = .false., pcor_checked = .false.
contains
  !
  subroutine update_bcs(u, v, w, uwb, uwt)
    real(rp), intent(inout), dimension(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng) :: u, v, w
    real(rp), intent(in) :: uwb, uwt
    call tic('bc:halo_xz');  call halo_xz3(u, v, w);                       call toc('bc:halo_xz')
    call tic('bc:ghost_y');  call bc_ghost_y(u, v, w, uwb, uwt);               call toc('bc:ghost_y')
  end subroutine update_bcs
  !
  ! y ghost cells: odd reflection about the wall value for u,w (cell centres);
  ! v = 0 at the walls and cubic extrapolation through faces 0..3 for v
  ! ghosts (identical to the one-sided divergence closure in the tables).
  subroutine bc_ghost_y(u, v, w, uwb, uwt)
    real(rp), intent(inout), dimension(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng) :: u, v, w
    real(rp), intent(in) :: uwb, uwt
    integer :: i, k, m, n
    n = ny
    !$acc parallel loop collapse(2) default(present)
    do k = 1-ng, nzl+ng
      do i = 1-ng, nxl+ng
        !$acc loop seq
        do m = 1, ngy
          u(i,1-m,k) = 2*uwb - u(i,m,k)
          u(i,n+m,k) = 2*uwt - u(i,n+1-m,k)
          w(i,1-m,k) = -w(i,m,k)
          w(i,n+m,k) = -w(i,n+1-m,k)
        end do
        v(i,0,k) = 0._rp
        v(i,n,k) = 0._rp
        v(i,-1,k)  =  4*v(i,0,k) -  6*v(i,1,k)   +  4*v(i,2,k)   -   v(i,3,k)
        v(i,-2,k)  = 10*v(i,0,k) - 20*v(i,1,k)   + 15*v(i,2,k)   - 4*v(i,3,k)
        v(i,-3,k)  = 0._rp
        v(i,n+1,k) =  4*v(i,n,k) -  6*v(i,n-1,k) +  4*v(i,n-2,k) -   v(i,n-3,k)
        v(i,n+2,k) = 10*v(i,n,k) - 20*v(i,n-1,k) + 15*v(i,n-2,k) - 4*v(i,n-3,k)
        v(i,n+3,k) = 0._rp
        v(i,n+4,k) = 0._rp
      end do
    end do
  end subroutine bc_ghost_y
  !
  !---------------------------------------------------------------------
  ! momentum right-hand side  r = -conv + nu*lap + f  (explicit scheme)
  !---------------------------------------------------------------------
  subroutine momentum_rhs(u, v, w, ru, rv, rw, hc, hf, lyu, lyu_bc, lyv, dx, dz, nu, fx, uwb, uwt, yvis)
    real(rp), intent(in), dimension(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng) :: u, v, w
    real(rp), intent(out), dimension(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng) :: ru, rv, rw
    real(rp), intent(in) :: hc(jlo:jhi), hf(jlo:jhi)
    real(rp), intent(in) :: lyu(-nbmax:nbmax,1:ny), lyu_bc(2,1:ny), lyv(-nbmax:nbmax,0:ny)
    real(rp), intent(in) :: dx, dz, nu, fx, uwb, uwt
    real(rp), intent(in) :: yvis   ! 1: wall-normal viscous term explicit, 0: omitted
    ! mode 0: the arrays of the fused mode are not referenced (ru/rv/rw, u and lyv stand in for them)
    call mom_core(0, u, v, w, ru, rv, rw, ru, rv, rw, u, lyv, hc, hf, lyu, lyu_bc, lyv, dx, dz, nu, fx, &
                  uwb, uwt, yvis, 0._rp, 0._rp, 0._rp, 0._rp, 0._rp)
  end subroutine momentum_rhs
  !
  ! implicit wall-normal viscous term: right-hand side of the y-solves (see the header), ruo <- N
  ! gdt = gamma*dt, zdt = zeta*dt, cexp = (1-theta)*beta*dt*nu, ctot = beta*dt*nu, pfac = beta*dt
  subroutine momentum_rhs_imp(u, v, w, ru, rv, rw, ruo, rvo, rwo, p, gpt, hc, hf, lyu, lyu_bc, lyv, dx, dz, &
                              nu, fx, uwb, uwt, gdt, zdt, cexp, ctot, pfac)
    real(rp), intent(in), dimension(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng) :: u, v, w, p
    real(rp), intent(inout), dimension(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng) :: ru, rv, rw, ruo, rvo, rwo
    real(rp), intent(in) :: gpt(-nbmax:nbmax,0:ny), hc(jlo:jhi), hf(jlo:jhi)
    real(rp), intent(in) :: lyu(-nbmax:nbmax,1:ny), lyu_bc(2,1:ny), lyv(-nbmax:nbmax,0:ny)
    real(rp), intent(in) :: dx, dz, nu, fx, uwb, uwt, gdt, zdt, cexp, ctot, pfac
    call mom_core(1, u, v, w, ru, rv, rw, ruo, rvo, rwo, p, gpt, hc, hf, lyu, lyu_bc, lyv, dx, dz, nu, fx, &
                  uwb, uwt, 0._rp, gdt, zdt, cexp, ctot, pfac)
  end subroutine momentum_rhs_imp
  !
  recursive subroutine mom_core(mode, u, v, w, ru, rv, rw, ruo, rvo, rwo, p, gpt, hc, hf, lyu, lyu_bc, lyv, dx, dz, nu, fx, &
                      uwb, uwt, yvis, gdt, zdt, cexp, ctot, pfac)
    integer,  intent(in) :: mode
    real(rp), intent(in), dimension(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng) :: u, v, w, p
    real(rp), intent(inout), dimension(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng) :: ru, rv, rw, ruo, rvo, rwo
    real(rp), intent(in) :: gpt(-nbmax:nbmax,0:ny), hc(jlo:jhi), hf(jlo:jhi)
    real(rp), intent(in) :: lyu(-nbmax:nbmax,1:ny), lyu_bc(2,1:ny), lyv(-nbmax:nbmax,0:ny)
    real(rp), intent(in) :: dx, dz, nu, fx, uwb, uwt, yvis, gdt, zdt, cexp, ctot, pfac
    integer  :: i, j, k, m, nxl_, nzl_, ny_
    real(rp) :: idx, idz, idx2, idz2, cx, cy, cz, vl, vb, lap, rn, gp, pgx, pgz
    real(rp) :: fm3, fm1, fp1, fp3, cnv
    logical  :: fused, cu, cv, cw
    integer  :: kb, kc, nkb
    nxl_ = nxl; nzl_ = nzl; ny_ = ny
    kc = max(kchunk, 1); nkb = (nzl_ + kc - 1)/kc
    idx = 1/dx; idz = 1/dz; idx2 = idx**2; idz2 = idz**2
    pgx = pfac/dx; pgz = pfac/dz; fused = (mode == 1)
    !
    ! mom_cuf: the equations of mom_cuf_eqs by the CUDA Fortran kernels of mod_cuf (shared-memory
    ! tiling; test). First call: reference result of the OpenACC code (this routine, all equations)
    ! into cuf_r*, compared with the CUDA results at the end.
    cu = .false.; cv = .false.; cw = .false.
    if (mom_cuf .and. .not. cuf_ref) then
      cu = index(mom_cuf_eqs, 'u') > 0; cv = index(mom_cuf_eqs, 'v') > 0; cw = index(mom_cuf_eqs, 'w') > 0
      if (.not. cuf_checked(mode)) then
        allocate(cuf_ru, mold=ru); allocate(cuf_rv, mold=ru); allocate(cuf_rw, mold=ru)
        allocate(cuf_ruo, mold=ru); allocate(cuf_rvo, mold=ru); allocate(cuf_rwo, mold=ru)
        !$acc enter data create(cuf_ru, cuf_rv, cuf_rw, cuf_ruo, cuf_rvo, cuf_rwo)
        call copy3(ruo, cuf_ruo); call copy3(rvo, cuf_rvo); call copy3(rwo, cuf_rwo)
        cuf_ref = .true.
        call mom_core(mode, u, v, w, cuf_ru, cuf_rv, cuf_rw, cuf_ruo, cuf_rvo, cuf_rwo, p, gpt, hc, hf, lyu, &
                      lyu_bc, lyv, dx, dz, nu, fx, uwb, uwt, yvis, gdt, zdt, cexp, ctot, pfac)
        cuf_ref = .false.
      end if
    end if
    !
    !=========================== u-equation (x-face i, y-centre j, z-centre k)
    if (cu) then
#ifdef _CUF
      !$acc host_data use_device(u, v, w, p, ru, ruo, hc, lyu, lyu_bc)
      call mom_u_cuf(u, v, w, p, ru, ruo, hc, lyu, lyu_bc, nxl_, ny_, nzl_, jlo, jhi, kchunk, mode, &
                     idx, idz, idx2, idz2, nu, fx, uwb, uwt, yvis, gdt, zdt, cexp, ctot, pgx, &
                     merge(2, 1, mom_cuf_u2))
      !$acc end host_data
#endif
    else if (mom_split) then
      ! convective part into ru
      if (kchunk > 1) then
        !$acc parallel loop gang vector collapse(3) default(present) private(cx,cy,cz,fm3,fm1,fp1,fp3)
        do kb = 1, nkb
          do j = 1, ny_
            do i = 1, nxl_
              !$acc loop seq
              do k = (kb-1)*kc+1, min(kb*kc, nzl_)
#include "mom_u_c.inc"
                ru(i,j,k) = cx+cy+cz
              end do
            end do
          end do
        end do
      else
        !$acc parallel loop gang vector collapse(3) default(present) private(cx,cy,cz,fm3,fm1,fp1,fp3)
        do k = 1, nzl_
          do j = 1, ny_
            do i = 1, nxl_
#include "mom_u_c.inc"
              ru(i,j,k) = cx+cy+cz
            end do
          end do
        end do
      end if
      ! the rest
      if (kchunk > 1) then
        !$acc parallel loop gang vector collapse(3) default(present) private(vl,vb,lap,rn,gp,cnv)
        do kb = 1, nkb
          do j = 1, ny_
            do i = 1, nxl_
              !$acc loop seq
              do k = (kb-1)*kc+1, min(kb*kc, nzl_)
                cnv = ru(i,j,k)
#include "mom_u_v.inc"
              end do
            end do
          end do
        end do
      else
        !$acc parallel loop gang vector collapse(3) default(present) private(vl,vb,lap,rn,gp,cnv)
        do k = 1, nzl_
          do j = 1, ny_
            do i = 1, nxl_
              cnv = ru(i,j,k)
#include "mom_u_v.inc"
            end do
          end do
        end do
      end if
    else if (kchunk > 1) then
      ! each thread steps through kchunk consecutive z points
      !$acc parallel loop gang vector collapse(3) default(present) private(cx,cy,cz,vl,vb,lap,rn,gp,fm3,fm1,fp1,fp3,cnv)
      do kb = 1, nkb
        do j = 1, ny_
          do i = 1, nxl_
            !$acc loop seq
            do k = (kb-1)*kc+1, min(kb*kc, nzl_)
#include "mom_u.inc"
            end do
          end do
        end do
      end do
    else if (zmarch) then
      !$acc parallel loop gang vector collapse(2) default(present) private(cx,cy,cz,vl,vb,lap,rn,gp,fm3,fm1,fp1,fp3,cnv)
      do j = 1, ny_
        do i = 1, nxl_
          !$acc loop seq
          do k = 1, nzl_
#include "mom_u.inc"
          end do
        end do
      end do
    else
      !$acc parallel loop gang vector collapse(3) default(present) private(cx,cy,cz,vl,vb,lap,rn,gp,fm3,fm1,fp1,fp3,cnv)
      do k = 1, nzl_
        do j = 1, ny_
          do i = 1, nxl_
#include "mom_u.inc"
          end do
        end do
      end do
    end if
    !
    !=========================== v-equation (x-centre i, y-face j, z-centre k)
    if (cv) then
#ifdef _CUF
      !$acc host_data use_device(u, v, w, p, rv, rvo, hc, hf, lyv, gpt)
      call mom_v_cuf(u, v, w, p, rv, rvo, hc, hf, lyv, gpt, nxl_, ny_, nzl_, jlo, jhi, kchunk, mode, &
                     idx, idz, idx2, idz2, nu, yvis, gdt, zdt, cexp, pfac)
      !$acc end host_data
#endif
    else if (mom_split) then
      if (kchunk > 1) then
        !$acc parallel loop gang vector collapse(3) default(present) private(cx,cy,cz,fm3,fm1,fp1,fp3)
        do kb = 1, nkb
          do j = 1, ny_-1
            do i = 1, nxl_
              !$acc loop seq
              do k = (kb-1)*kc+1, min(kb*kc, nzl_)
#include "mom_v_c.inc"
                rv(i,j,k) = cx+cy+cz
              end do
            end do
          end do
        end do
        !$acc parallel loop gang vector collapse(3) default(present) private(vl,vb,lap,rn,gp,cnv)
        do kb = 1, nkb
          do j = 1, ny_-1
            do i = 1, nxl_
              !$acc loop seq
              do k = (kb-1)*kc+1, min(kb*kc, nzl_)
                cnv = rv(i,j,k)
#include "mom_v_v.inc"
              end do
            end do
          end do
        end do
      else
        !$acc parallel loop gang vector collapse(3) default(present) private(cx,cy,cz,fm3,fm1,fp1,fp3)
        do k = 1, nzl_
          do j = 1, ny_-1
            do i = 1, nxl_
#include "mom_v_c.inc"
              rv(i,j,k) = cx+cy+cz
            end do
          end do
        end do
        !$acc parallel loop gang vector collapse(3) default(present) private(vl,vb,lap,rn,gp,cnv)
        do k = 1, nzl_
          do j = 1, ny_-1
            do i = 1, nxl_
              cnv = rv(i,j,k)
#include "mom_v_v.inc"
            end do
          end do
        end do
      end if
    else if (kchunk > 1) then
      ! each thread steps through kchunk consecutive z points
      !$acc parallel loop gang vector collapse(3) default(present) private(cx,cy,cz,vl,vb,lap,rn,gp,fm3,fm1,fp1,fp3,cnv)
      do kb = 1, nkb
        do j = 1, ny_-1
          do i = 1, nxl_
            !$acc loop seq
            do k = (kb-1)*kc+1, min(kb*kc, nzl_)
#include "mom_v.inc"
            end do
          end do
        end do
      end do
    else if (zmarch) then
      !$acc parallel loop gang vector collapse(2) default(present) private(cx,cy,cz,vl,vb,lap,rn,gp,fm3,fm1,fp1,fp3,cnv)
      do j = 1, ny_-1
        do i = 1, nxl_
          !$acc loop seq
          do k = 1, nzl_
#include "mom_v.inc"
          end do
        end do
      end do
    else
      !$acc parallel loop gang vector collapse(3) default(present) private(cx,cy,cz,vl,vb,lap,rn,gp,fm3,fm1,fp1,fp3,cnv)
      do k = 1, nzl_
        do j = 1, ny_-1
          do i = 1, nxl_
#include "mom_v.inc"
          end do
        end do
      end do
    end if
    !
    !=========================== w-equation (x-centre i, y-centre j, z-face k)
    if (cw) then
#ifdef _CUF
      !$acc host_data use_device(u, v, w, p, rw, rwo, hc, lyu)
      call mom_w_cuf(u, v, w, p, rw, rwo, hc, lyu, nxl_, ny_, nzl_, jlo, jhi, kchunk, mode, &
                     idx, idz, idx2, idz2, nu, yvis, gdt, zdt, cexp, pgz)
      !$acc end host_data
#endif
    else if (mom_split) then
      if (kchunk > 1) then
        !$acc parallel loop gang vector collapse(3) default(present) private(cx,cy,cz,fm3,fm1,fp1,fp3)
        do kb = 1, nkb
          do j = 1, ny_
            do i = 1, nxl_
              !$acc loop seq
              do k = (kb-1)*kc+1, min(kb*kc, nzl_)
#include "mom_w_c.inc"
                rw(i,j,k) = cx+cy+cz
              end do
            end do
          end do
        end do
        !$acc parallel loop gang vector collapse(3) default(present) private(vl,vb,lap,rn,gp,cnv)
        do kb = 1, nkb
          do j = 1, ny_
            do i = 1, nxl_
              !$acc loop seq
              do k = (kb-1)*kc+1, min(kb*kc, nzl_)
                cnv = rw(i,j,k)
#include "mom_w_v.inc"
              end do
            end do
          end do
        end do
      else
        !$acc parallel loop gang vector collapse(3) default(present) private(cx,cy,cz,fm3,fm1,fp1,fp3)
        do k = 1, nzl_
          do j = 1, ny_
            do i = 1, nxl_
#include "mom_w_c.inc"
              rw(i,j,k) = cx+cy+cz
            end do
          end do
        end do
        !$acc parallel loop gang vector collapse(3) default(present) private(vl,vb,lap,rn,gp,cnv)
        do k = 1, nzl_
          do j = 1, ny_
            do i = 1, nxl_
              cnv = rw(i,j,k)
#include "mom_w_v.inc"
            end do
          end do
        end do
      end if
    else if (kchunk > 1) then
      ! each thread steps through kchunk consecutive z points
      !$acc parallel loop gang vector collapse(3) default(present) private(cx,cy,cz,vl,vb,lap,rn,gp,fm3,fm1,fp1,fp3,cnv)
      do kb = 1, nkb
        do j = 1, ny_
          do i = 1, nxl_
            !$acc loop seq
            do k = (kb-1)*kc+1, min(kb*kc, nzl_)
#include "mom_w.inc"
            end do
          end do
        end do
      end do
    else if (zmarch) then
      !$acc parallel loop gang vector collapse(2) default(present) private(cx,cy,cz,vl,vb,lap,rn,gp,fm3,fm1,fp1,fp3,cnv)
      do j = 1, ny_
        do i = 1, nxl_
          !$acc loop seq
          do k = 1, nzl_
#include "mom_w.inc"
          end do
        end do
      end do
    else
      !$acc parallel loop gang vector collapse(3) default(present) private(cx,cy,cz,vl,vb,lap,rn,gp,fm3,fm1,fp1,fp3,cnv)
      do k = 1, nzl_
        do j = 1, ny_
          do i = 1, nxl_
#include "mom_w.inc"
          end do
        end do
      end do
    end if
    if (mom_cuf .and. .not. cuf_ref .and. .not. cuf_checked(mode)) call check_cuf(mode, ru, rv, rw, ruo, rvo, rwo, cu, cv, cw)
  end subroutine mom_core
  !
  ! b <- a (interior and halos)
  subroutine copy3(a, b)
    real(rp), intent(in),  dimension(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng) :: a
    real(rp), intent(out), dimension(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng) :: b
    integer :: i, j, k, nxl_, nzl_
    nxl_ = nxl; nzl_ = nzl
    !$acc parallel loop collapse(3) default(present)
    do k = 1-ng, nzl_+ng
      do j = jlo, jhi
        do i = 1-ng, nxl_+ng
          b(i,j,k) = a(i,j,k)
        end do
      end do
    end do
  end subroutine copy3
  !
  ! mom_cuf, first call of each mode: results of the CUDA kernels (ru, rv, rw, and ruo, rvo, rwo in the
  ! fused mode 1) against the OpenACC reference (cuf_r*); max |difference| and max |value| over all ranks to
  ! standard output. Any difference (the kernels are bit-identical): the reference result is kept and the
  ! equation is done by the OpenACC kernel from then on (its letter removed from mom_cuf_eqs).
  subroutine check_cuf(mode, ru, rv, rw, ruo, rvo, rwo, cu, cv, cw)
    integer,  intent(in) :: mode
    real(rp), intent(inout), dimension(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng) :: ru, rv, rw, ruo, rvo, rwo
    logical,  intent(in) :: cu, cv, cw
    cuf_checked(mode) = .true.
    if (cu) call check_eq('u', ru, cuf_ru, ruo, cuf_ruo, ny)
    if (cv) call check_eq('v', rv, cuf_rv, rvo, cuf_rvo, ny-1)
    if (cw) call check_eq('w', rw, cuf_rw, rwo, cuf_rwo, ny)
    !$acc exit data delete(cuf_ru, cuf_rv, cuf_rw, cuf_ruo, cuf_rvo, cuf_rwo)
    deallocate(cuf_ru, cuf_rv, cuf_rw, cuf_ruo, cuf_rvo, cuf_rwo)
  contains
    subroutine check_eq(c, a, ar, ao, aro, jm)
      character(len=1), intent(in) :: c
      real(rp), intent(inout), dimension(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng) :: a, ao
      real(rp), intent(in), dimension(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng) :: ar, aro
      integer, intent(in) :: jm
      real(rp) :: d1, m1, d2, m2
      integer  :: n
      call max_diff(a, ar, d1, m1, jm, .true.)
      d2 = 0; m2 = 0
      if (mode == 1) call max_diff(ao, aro, d2, m2, jm, .true.)     ! (mode 0: ao is a)
      if (myid == 0) then
        write(*,'(a,i0,3a,es10.3,3a,es10.3)') ' mom_cuf check (all ranks, mode ', mode, '): r', c, &
          '  max |CUDA - OpenACC| =', d1, ', max |r', c, '| =', m1
        if (mode == 1) write(*,'(a,i0,3a,es10.3,3a,es10.3)') ' mom_cuf check (all ranks, mode ', mode, '): r', c, &
          'o max |CUDA - OpenACC| =', d2, ', max |r', c, 'o| =', m2
      end if
      if (d1 > 0 .or. d2 > 0) then
        call copy3(ar, a)
        if (mode == 1) call copy3(aro, ao)
        n = index(mom_cuf_eqs, c)
        mom_cuf_eqs(n:n) = ' '
        if (myid == 0) write(*,'(3a)') ' WARNING: mom_cuf: the CUDA kernel of the ', c, &
          '-equation differs from the OpenACC kernel; the OpenACC result is used, and the OpenACC kernel from now on'
      end if
    end subroutine check_eq
  end subroutine check_cuf
  !
  ! d = max |a - ar|, m = max |ar| over the interior points 1..nxl, 1..ny (or 1..jmax), 1..nzl of the rank
  ! (global = .true.: of all ranks)
  subroutine max_diff(a, ar, d, m, jmax, global)
    real(rp), intent(in), dimension(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng) :: a, ar
    real(rp), intent(out) :: d, m
    integer, intent(in), optional :: jmax
    logical, intent(in), optional :: global
    integer  :: i, j, k, nxl_, nzl_, ny_, ierr
    real(rp) :: dd, mm, buf(2)
    nxl_ = nxl; nzl_ = nzl; ny_ = ny
    if (present(jmax)) ny_ = jmax
    dd = 0; mm = 0
    !$acc parallel loop gang vector collapse(3) default(present) reduction(max:dd,mm)
    do k = 1, nzl_
      do j = 1, ny_
        do i = 1, nxl_
          dd = max(dd, abs(a(i,j,k) - ar(i,j,k))); mm = max(mm, abs(ar(i,j,k)))
        end do
      end do
    end do
    d = dd; m = mm
    if (present(global)) then
      if (global) then
        buf = [d, m]
        call MPI_Allreduce(MPI_IN_PLACE, buf, 2, MPI_DOUBLE_PRECISION, MPI_MAX, comm_cart, ierr)
        d = buf(1); m = buf(2)
      end if
    end if
  end subroutine max_diff
  !
  ! Boussinesq buoyancy of one scalar: (ru,rv,rw) += f*s, f = -ri*gvec, with s interpolated
  ! (4th order) from the cell centres to the u, v, w points (y ghosts of s must be valid)
  subroutine add_buoyancy(ru, rv, rw, s, f)
    real(rp), intent(inout), dimension(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng) :: ru, rv, rw
    real(rp), intent(in) :: s(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng), f(3)
    integer  :: i, j, k, nxl_, nzl_, ny_
    real(rp) :: fx, fy, fz
    nxl_ = nxl; nzl_ = nzl; ny_ = ny
    fx = f(1); fy = f(2); fz = f(3)
    !$acc parallel loop collapse(3) default(present)
    do k = 1, nzl_
      do j = 1, ny_
        do i = 1, nxl_
          if (fx /= 0._rp) ru(i,j,k) = ru(i,j,k) + fx*(b1*(s(i,j,k)+s(i+1,j,k)) - b3*(s(i-1,j,k)+s(i+2,j,k)))
          if (fz /= 0._rp) rw(i,j,k) = rw(i,j,k) + fz*(b1*(s(i,j,k)+s(i,j,k+1)) - b3*(s(i,j,k-1)+s(i,j,k+2)))
          if (fy /= 0._rp .and. j < ny_) &
            rv(i,j,k) = rv(i,j,k) + fy*(b1*(s(i,j,k)+s(i,j+1,k)) - b3*(s(i,j-1,k)+s(i,j+2,k)))
        end do
      end do
    end do
  end subroutine add_buoyancy
  !
  !---------------------------------------------------------------------
  ! divergence at cell centres (times fac), written into a y-pencil array;
  ! optionally (hc and usum present) also the local sum of u*hc over the rank (bulk velocity of the
  ! constant-flow-rate forcing, without a separate pass over u)
  !---------------------------------------------------------------------
  subroutine divergence(u, v, w, dvt, dx, dz, fac, d, hc, usum)
    real(rp), intent(in), dimension(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng) :: u, v, w
    real(rp), intent(in)  :: dvt(-nbmax:nbmax,1:ny), dx, dz, fac
    real(rp), intent(out) :: d(nxl, ny, nzl)
    real(rp), intent(in),  optional :: hc(jlo:jhi)
    real(rp), intent(out), optional :: usum
    integer  :: i, j, k, m, nxl_, nzl_, ny_
    real(rp) :: idx, idz, s, su, h
    nxl_ = nxl; nzl_ = nzl; ny_ = ny
    idx = 1/dx; idz = 1/dz
    if (present(usum)) then
      ! gang over (k, j), vector over i: a reduction over collapse(3) is capped at 65535 gangs
      su = 0._rp
      !$acc parallel loop gang collapse(2) default(present) private(h) reduction(+:su)
      do k = 1, nzl_
        do j = 1, ny_
          h = hc(j)
          !$acc loop vector private(s) reduction(+:su)
          do i = 1, nxl_
            s = (a1*(u(i,j,k)-u(i-1,j,k)) - a3*(u(i+1,j,k)-u(i-2,j,k)))*idx &
              + (a1*(w(i,j,k)-w(i,j,k-1)) - a3*(w(i,j,k+1)-w(i,j,k-2)))*idz
            !$acc loop seq
            do m = -nbmax, nbmax
              s = s + dvt(m,j)*v(i,j+m,k)
            end do
            d(i,j,k) = s*fac
            su = su + u(i,j,k)*h
          end do
        end do
      end do
      usum = su
      return
    end if
    !$acc parallel loop collapse(3) default(present) private(s)
    do k = 1, nzl_
      do j = 1, ny_
        do i = 1, nxl_
          s = (a1*(u(i,j,k)-u(i-1,j,k)) - a3*(u(i+1,j,k)-u(i-2,j,k)))*idx &
            + (a1*(w(i,j,k)-w(i,j,k-1)) - a3*(w(i,j,k+1)-w(i,j,k-2)))*idz
          !$acc loop seq
          do m = -nbmax, nbmax
            s = s + dvt(m,j)*v(i,j+m,k)
          end do
          d(i,j,k) = s*fac
        end do
      end do
    end do
  end subroutine divergence
  !
  !---------------------------------------------------------------------
  ! projection step  u = u - fac*grad(p) + du   (p needs x/z halos; du: shift of u, constant flow rate)
  !---------------------------------------------------------------------
  subroutine correct_vel(u, v, w, p, gpt, dx, dz, fac, du)
    real(rp), intent(inout), dimension(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng) :: u, v, w
    real(rp), intent(in) :: p(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    real(rp), intent(in) :: gpt(-nbmax:nbmax,0:ny), dx, dz, fac
    real(rp), intent(in), optional :: du
    integer  :: i, j, k, m, nxl_, nzl_, ny_
    real(rp) :: fx, fz, s, sh
    nxl_ = nxl; nzl_ = nzl; ny_ = ny
    fx = fac/dx; fz = fac/dz
    sh = 0._rp
    if (present(du)) sh = du
    !$acc parallel loop collapse(3) default(present) private(s)
    do k = 1, nzl_
      do j = 1, ny_
        do i = 1, nxl_
          u(i,j,k) = (u(i,j,k) - fx*(a1*(p(i+1,j,k)-p(i,j,k)) - a3*(p(i+2,j,k)-p(i-1,j,k)))) + sh
          w(i,j,k) = w(i,j,k) - fz*(a1*(p(i,j,k+1)-p(i,j,k)) - a3*(p(i,j,k+2)-p(i,j,k-1)))
          if (j < ny_) then
            s = 0._rp
            !$acc loop seq
            do m = -nbmax, nbmax
              s = s + gpt(m,j)*p(i,j+m,k)
            end do
            v(i,j,k) = v(i,j,k) - fac*s
          end if
        end do
      end do
    end do
  end subroutine correct_vel
  !
  ! p = p + phi in the x/z halos (rows 1..ny), phi with valid halos: p and phi had consistent halos, so this
  ! is the result of a halo exchange of p after the update of its interior, bit for bit, without the exchange
  ! (the incremental projection exchanges phi only). The y ghost rows of p are not changed by the projection.
  subroutine add_halo_xz(p, phi)
    real(rp), intent(inout) :: p(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    real(rp), intent(in)    :: phi(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    integer :: i, j, k, nxl_, nzl_, ny_
    nxl_ = nxl; nzl_ = nzl; ny_ = ny
    !$acc parallel loop collapse(3) default(present)
    do k = 1, nzl_
      do j = 1, ny_
        do i = 1, ng
          p(i-ng,  j, k) = p(i-ng,  j, k) + phi(i-ng,  j, k)
          p(nxl_+i, j, k) = p(nxl_+i, j, k) + phi(nxl_+i, j, k)
        end do
      end do
    end do
    !$acc parallel loop collapse(3) default(present)
    do k = 1, ng
      do j = 1, ny_
        do i = 1-ng, nxl_+ng
          p(i, j, k-ng)   = p(i, j, k-ng)   + phi(i, j, k-ng)
          p(i, j, nzl_+k) = p(i, j, nzl_+k) + phi(i, j, nzl_+k)
        end do
      end do
    end do
  end subroutine add_halo_xz
  !
  !---------------------------------------------------------------------
  ! incremental projection, divergence d = div(u*)*fac (and the local sum of u*hc for 'cfr'):
  ! divergence, or with proj_cuf the CUDA kernel div_cuf (the sum of u*hc then by usum_acc, the same
  ! OpenACC reduction as in divergence). First CUDA call: d compared with divergence (all ranks).
  !---------------------------------------------------------------------
  subroutine proj_divergence(u, v, w, dvt, dx, dz, fac, d, hc, usum)
    real(rp), intent(in), dimension(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng) :: u, v, w
    real(rp), intent(in)  :: dvt(-nbmax:nbmax,1:ny), dx, dz, fac
    real(rp), intent(out) :: d(nxl, ny, nzl)
    real(rp), intent(in),  optional :: hc(jlo:jhi)
    real(rp), intent(out), optional :: usum
    real(rp), allocatable :: dr(:,:,:)
    real(rp) :: ur, idx, idz, buf(3), dd, mm
    integer  :: i, j, k, nxl_, nzl_, ny_, ierr
    if (.not. (proj_cuf .and. proj_cuf_div .and. pdiv_on)) then
      if (present(usum)) then
        call divergence(u, v, w, dvt, dx, dz, fac, d, hc, usum)
      else
        call divergence(u, v, w, dvt, dx, dz, fac, d)
      end if
      return
    end if
#ifdef _CUF
    nxl_ = nxl; nzl_ = nzl; ny_ = ny
    idx = 1/dx; idz = 1/dz
    !$acc host_data use_device(u, v, w, d, dvt)
    call div_cuf(u, v, w, d, dvt, nxl_, ny_, nzl_, jlo, jhi, kchunk, proj_cuf_ty, idx, idz, fac)
    !$acc end host_data
    if (present(usum)) call usum_acc(u, hc, usum)
    if (pdiv_checked) return
    pdiv_checked = .true.
    allocate(dr(nxl, ny, nzl))
    !$acc enter data create(dr)
    ur = 0
    if (present(usum)) then
      call divergence(u, v, w, dvt, dx, dz, fac, dr, hc, ur)
    else
      call divergence(u, v, w, dvt, dx, dz, fac, dr)
    end if
    dd = 0; mm = 0
    !$acc parallel loop gang vector collapse(3) default(present) reduction(max:dd,mm)
    do k = 1, nzl_
      do j = 1, ny_
        do i = 1, nxl_
          dd = max(dd, abs(d(i,j,k) - dr(i,j,k))); mm = max(mm, abs(dr(i,j,k)))
        end do
      end do
    end do
    buf = [dd, mm, 0._rp]
    if (present(usum)) buf(3) = abs(usum - ur)/max(abs(ur), tiny(ur))
    call MPI_Allreduce(MPI_IN_PLACE, buf, 3, MPI_DOUBLE_PRECISION, MPI_MAX, comm_cart, ierr)
    if (myid == 0) then
      write(*,'(a,es10.3,a,es10.3)') ' proj_cuf check (all ranks): div max |CUDA - OpenACC| =', buf(1), &
        ', max |div| =', buf(2)
      if (present(usum)) write(*,'(a,es10.3)') ' proj_cuf check (all ranks): sum u*hc, relative difference =', buf(3)
    end if
    if (buf(1) > 0) then
      !$acc parallel loop collapse(3) default(present)
      do k = 1, nzl_
        do j = 1, ny_
          do i = 1, nxl_
            d(i,j,k) = dr(i,j,k)
          end do
        end do
      end do
      if (present(usum)) usum = ur
      pdiv_on = .false.
      if (myid == 0) write(*,'(a)') ' WARNING: proj_cuf: the CUDA divergence kernel differs from the OpenACC '// &
        'kernel; the OpenACC result is used, and the OpenACC kernel from now on'
    end if
    !$acc exit data delete(dr)
    deallocate(dr)
#endif
  end subroutine proj_divergence
  !
  ! local sum of u*hc (as in divergence: same loops and reduction)
  subroutine usum_acc(u, hc, usum)
    real(rp), intent(in)  :: u(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng), hc(jlo:jhi)
    real(rp), intent(out) :: usum
    integer  :: i, j, k, nxl_, nzl_, ny_
    real(rp) :: su, h
    nxl_ = nxl; nzl_ = nzl; ny_ = ny
    su = 0._rp
    !$acc parallel loop gang collapse(2) default(present) private(h) reduction(+:su)
    do k = 1, nzl_
      do j = 1, ny_
        h = hc(j)
        !$acc loop vector reduction(+:su)
        do i = 1, nxl_
          su = su + u(i,j,k)*h
        end do
      end do
    end do
    usum = su
  end subroutine usum_acc
  !
  !---------------------------------------------------------------------
  ! incremental projection, correction: phi = py (Poisson solution) with x/z halos in ph (ru),
  ! p = p + phi (halos included, add_halo_xz), u = u* - fac*grad(phi) + du.
  ! OpenACC: ph = py, p = p + py (one loop), halo exchange of ph, correct_vel.
  ! proj_cuf: only the boundary layers of ph that the halo exchange sends are copied from py; the CUDA
  ! kernel corr_cuf reads phi from py (interior) and ph (halos) and updates u, v, w and p in one pass.
  ! First CUDA call: compared with the OpenACC result (all ranks).
  !---------------------------------------------------------------------
  subroutine proj_correct(u, v, w, p, ph, py, gpt, dx, dz, fac, du)
    real(rp), intent(inout), dimension(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng) :: u, v, w, p, ph
    real(rp), intent(in) :: py(nxl, ny, nzl), gpt(-nbmax:nbmax,0:ny), dx, dz, fac, du
    real(rp), allocatable, dimension(:,:,:) :: ur, vr, wr, pr
    real(rp) :: fx, fz, d1, d2, d3, d4, m1, m2, m3, m4
    integer  :: i, j, k, nxl_, nzl_, ny_
    logical  :: chk
    nxl_ = nxl; nzl_ = nzl; ny_ = ny
    if (.not. (proj_cuf .and. pcor_on)) then
      call corr_acc(u, v, w, p, ph, py, gpt, dx, dz, fac, du)
      return
    end if
#ifdef _CUF
    chk = .not. pcor_checked
    if (chk) then
      ! reference: the OpenACC path on copies (it also fills ph completely and exchanges its halos)
      allocate(ur, mold=u); allocate(vr, mold=u); allocate(wr, mold=u); allocate(pr, mold=u)
      !$acc enter data create(ur, vr, wr, pr)
      call copy3(u, ur); call copy3(v, vr); call copy3(w, wr); call copy3(p, pr)
      call corr_acc(ur, vr, wr, pr, ph, py, gpt, dx, dz, fac, du)
    else
      ! boundary layers of ph sent by the halo exchange (x: i = 1..ng, nxl-ng+1..nxl; z: k = 1..ng,
      ! nzl-ng+1..nzl)
      !$acc parallel loop collapse(3) default(present)
      do k = 1, nzl_
        do j = 1, ny_
          do i = 1, ng
            ph(i, j, k) = py(i, j, k)
            ph(nxl_-ng+i, j, k) = py(nxl_-ng+i, j, k)
          end do
        end do
      end do
      !$acc parallel loop collapse(3) default(present)
      do k = 1, ng
        do j = 1, ny_
          do i = 1, nxl_
            ph(i, j, k) = py(i, j, k)
            ph(i, j, nzl_-ng+k) = py(i, j, nzl_-ng+k)
          end do
        end do
      end do
      call halo_xz(ph)
    end if
    call add_halo_xz(p, ph)
    fx = fac/dx; fz = fac/dz
    !$acc host_data use_device(u, v, w, p, ph, py, gpt)
    call corr_cuf(u, v, w, p, ph, py, gpt, nxl_, ny_, nzl_, jlo, jhi, kchunk, proj_cuf_ty, fx, fz, fac, du)
    !$acc end host_data
    if (chk) then
      pcor_checked = .true.
      call max_diff(u, ur, d1, m1, ny, .true.)
      call max_diff(v, vr, d2, m2, ny-1, .true.)
      call max_diff(w, wr, d3, m3, ny, .true.)
      call max_diff(p, pr, d4, m4, ny, .true.)
      if (myid == 0) write(*,'(a,4(a,es10.3))') ' proj_cuf check (all ranks): correction max |CUDA - OpenACC|', &
        ' u', d1, ', v', d2, ', w', d3, ', p', d4
      if (max(d1, d2, d3, d4) > 0) then
        call copy3(ur, u); call copy3(vr, v); call copy3(wr, w); call copy3(pr, p)
        pcor_on = .false.
        if (myid == 0) write(*,'(a)') ' WARNING: proj_cuf: the CUDA correction kernel differs from the OpenACC '// &
          'code; the OpenACC result is used, and the OpenACC code from now on'
      end if
      !$acc exit data delete(ur, vr, wr, pr)
      deallocate(ur, vr, wr, pr)
    end if
#endif
  end subroutine proj_correct
  !
  ! OpenACC correction: ph = py, p = p + py, halo exchange of ph, halos of p from those of ph, correct_vel
  subroutine corr_acc(u, v, w, p, ph, py, gpt, dx, dz, fac, du)
    real(rp), intent(inout), dimension(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng) :: u, v, w, p, ph
    real(rp), intent(in) :: py(nxl, ny, nzl), gpt(-nbmax:nbmax,0:ny), dx, dz, fac, du
    integer :: i, j, k, nxl_, nzl_, ny_
    nxl_ = nxl; nzl_ = nzl; ny_ = ny
    !$acc parallel loop collapse(3) default(present)
    do k = 1, nzl_
      do j = 1, ny_
        do i = 1, nxl_
          ph(i,j,k) = py(i,j,k)
          p(i,j,k)  = p(i,j,k) + py(i,j,k)
        end do
      end do
    end do
    call halo_xz(ph)
    call add_halo_xz(p, ph)   ! halos of p from those of phi (no halo exchange of p)
    call correct_vel(u, v, w, ph, gpt, dx, dz, fac, du)
  end subroutine corr_acc
end module mod_rhs
