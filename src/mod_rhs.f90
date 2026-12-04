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
! Each thread steps through z (parallel over x and y, sequential in z), so
! that the planes k-3..k+3 of the stencil stay in the caches.
!-----------------------------------------------------------------------
module mod_rhs
  use mod_types
  use mod_decomp
  use mod_timer
  implicit none
  private
  public :: update_bcs, bc_ghost_y, momentum_rhs, momentum_rhs_imp, divergence, correct_vel, add_buoyancy
contains
  !
  subroutine update_bcs(u, v, w, uwb, uwt)
    real(rp), intent(inout), dimension(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng) :: u, v, w
    real(rp), intent(in) :: uwb, uwt
    call tic('bc:halo_xz');  call halo_xz(u); call halo_xz(v); call halo_xz(w); call toc('bc:halo_xz')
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
  subroutine mom_core(mode, u, v, w, ru, rv, rw, ruo, rvo, rwo, p, gpt, hc, hf, lyu, lyu_bc, lyv, dx, dz, nu, fx, &
                      uwb, uwt, yvis, gdt, zdt, cexp, ctot, pfac)
    integer,  intent(in) :: mode
    real(rp), intent(in), dimension(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng) :: u, v, w, p
    real(rp), intent(inout), dimension(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng) :: ru, rv, rw, ruo, rvo, rwo
    real(rp), intent(in) :: gpt(-nbmax:nbmax,0:ny), hc(jlo:jhi), hf(jlo:jhi)
    real(rp), intent(in) :: lyu(-nbmax:nbmax,1:ny), lyu_bc(2,1:ny), lyv(-nbmax:nbmax,0:ny)
    real(rp), intent(in) :: dx, dz, nu, fx, uwb, uwt, yvis, gdt, zdt, cexp, ctot, pfac
    integer  :: i, j, k, m, nxl_, nzl_, ny_
    real(rp) :: idx, idz, idx2, idz2, cx, cy, cz, vl, vb, lap, rn, gp, pgx, pgz
    real(rp) :: fm3, fm1, fp1, fp3
    logical  :: fused
    nxl_ = nxl; nzl_ = nzl; ny_ = ny
    idx = 1/dx; idz = 1/dz; idx2 = idx**2; idz2 = idz**2
    pgx = pfac/dx; pgz = pfac/dz; fused = (mode == 1)
    !
    !=========================== u-equation (x-face i, y-centre j, z-centre k)
    !$acc parallel loop gang vector collapse(2) default(present) private(cx,cy,cz,vl,vb,lap,rn,gp,fm3,fm1,fp1,fp3)
    do j = 1, ny_
      do i = 1, nxl_
        !$acc loop seq
        do k = 1, nzl_
          ! --- x: fluxing velocity at x-centres i-1, i, i+1, i+2
          fm3 = b1*(u(i-2,j,k)+u(i-1,j,k)) - b3*(u(i-3,j,k)+u(i  ,j,k))
          fm1 = b1*(u(i-1,j,k)+u(i  ,j,k)) - b3*(u(i-2,j,k)+u(i+1,j,k))
          fp1 = b1*(u(i  ,j,k)+u(i+1,j,k)) - b3*(u(i-1,j,k)+u(i+2,j,k))
          fp3 = b1*(u(i+1,j,k)+u(i+2,j,k)) - b3*(u(i  ,j,k)+u(i+3,j,k))
          cx = a1*(fp1*(u(i,j,k)+u(i+1,j,k)) - fm1*(u(i-1,j,k)+u(i,j,k))) &
             - a3*(fp3*(u(i,j,k)+u(i+3,j,k)) - fm3*(u(i-3,j,k)+u(i,j,k)))
          cx = 0.5_rp*cx*idx
          ! --- y: v interpolated in x at y-faces j-2, j-1, j, j+1
          fm3 = b1*(v(i,j-2,k)+v(i+1,j-2,k)) - b3*(v(i-1,j-2,k)+v(i+2,j-2,k))
          fm1 = b1*(v(i,j-1,k)+v(i+1,j-1,k)) - b3*(v(i-1,j-1,k)+v(i+2,j-1,k))
          fp1 = b1*(v(i,j  ,k)+v(i+1,j  ,k)) - b3*(v(i-1,j  ,k)+v(i+2,j  ,k))
          fp3 = b1*(v(i,j+1,k)+v(i+1,j+1,k)) - b3*(v(i-1,j+1,k)+v(i+2,j+1,k))
          cy = a1*(fp1*(u(i,j,k)+u(i,j+1,k)) - fm1*(u(i,j-1,k)+u(i,j,k))) &
             - a3*(fp3*(u(i,j,k)+u(i,j+3,k)) - fm3*(u(i,j-3,k)+u(i,j,k)))
          cy = 0.5_rp*cy/hc(j)
          ! --- z: w interpolated in x at z-faces k-2, k-1, k, k+1
          fm3 = b1*(w(i,j,k-2)+w(i+1,j,k-2)) - b3*(w(i-1,j,k-2)+w(i+2,j,k-2))
          fm1 = b1*(w(i,j,k-1)+w(i+1,j,k-1)) - b3*(w(i-1,j,k-1)+w(i+2,j,k-1))
          fp1 = b1*(w(i,j,k  )+w(i+1,j,k  )) - b3*(w(i-1,j,k  )+w(i+2,j,k  ))
          fp3 = b1*(w(i,j,k+1)+w(i+1,j,k+1)) - b3*(w(i-1,j,k+1)+w(i+2,j,k+1))
          cz = a1*(fp1*(u(i,j,k)+u(i,j,k+1)) - fm1*(u(i,j,k-1)+u(i,j,k))) &
             - a3*(fp3*(u(i,j,k)+u(i,j,k+3)) - fm3*(u(i,j,k-3)+u(i,j,k)))
          cz = 0.5_rp*cz*idz
          ! --- viscous
          vb = lyu_bc(1,j)*uwb + lyu_bc(2,j)*uwt
          vl = 0._rp
          !$acc loop seq
          do m = -nbmax, nbmax
            vl = vl + lyu(m,j)*u(i,j+m,k)
          end do
          lap = (l0*u(i,j,k) + l1*(u(i+1,j,k)+u(i-1,j,k)) + l2*(u(i+2,j,k)+u(i-2,j,k)) &
                 + l3*(u(i+3,j,k)+u(i-3,j,k)))*idx2 &
              + (l0*u(i,j,k) + l1*(u(i,j,k+1)+u(i,j,k-1)) + l2*(u(i,j,k+2)+u(i,j,k-2)) &
                 + l3*(u(i,j,k+3)+u(i,j,k-3)))*idz2 + yvis*(vl + vb)
          rn = -(cx+cy+cz) + nu*lap + fx
          if (fused) then
            ru(i,j,k) = u(i,j,k) + gdt*rn + zdt*ruo(i,j,k) + cexp*vl + ctot*vb &
                      - pgx*(a1*(p(i+1,j,k)-p(i,j,k)) - a3*(p(i+2,j,k)-p(i-1,j,k)))
            ruo(i,j,k) = rn
          else
            ru(i,j,k) = rn
          end if
        end do
      end do
    end do
    !
    !=========================== v-equation (x-centre i, y-face j, z-centre k)
    !$acc parallel loop gang vector collapse(2) default(present) private(cx,cy,cz,vl,vb,lap,rn,gp,fm3,fm1,fp1,fp3)
    do j = 1, ny_-1
      do i = 1, nxl_
        !$acc loop seq
        do k = 1, nzl_
          ! --- x: h*u interpolated in y at x-faces i-2, i-1, i, i+1
          fm3 = b1*(hc(j)*u(i-2,j,k)+hc(j+1)*u(i-2,j+1,k)) - b3*(hc(j-1)*u(i-2,j-1,k)+hc(j+2)*u(i-2,j+2,k))
          fm1 = b1*(hc(j)*u(i-1,j,k)+hc(j+1)*u(i-1,j+1,k)) - b3*(hc(j-1)*u(i-1,j-1,k)+hc(j+2)*u(i-1,j+2,k))
          fp1 = b1*(hc(j)*u(i  ,j,k)+hc(j+1)*u(i  ,j+1,k)) - b3*(hc(j-1)*u(i  ,j-1,k)+hc(j+2)*u(i  ,j+2,k))
          fp3 = b1*(hc(j)*u(i+1,j,k)+hc(j+1)*u(i+1,j+1,k)) - b3*(hc(j-1)*u(i+1,j-1,k)+hc(j+2)*u(i+1,j+2,k))
          cx = a1*(fp1*(v(i,j,k)+v(i+1,j,k)) - fm1*(v(i-1,j,k)+v(i,j,k))) &
             - a3*(fp3*(v(i,j,k)+v(i+3,j,k)) - fm3*(v(i-3,j,k)+v(i,j,k)))
          cx = 0.5_rp*cx*idx/hf(j)
          ! --- y: v interpolated in y at y-centres j-1, j, j+1, j+2
          fm3 = b1*(v(i,j-2,k)+v(i,j-1,k)) - b3*(v(i,j-3,k)+v(i,j  ,k))
          fm1 = b1*(v(i,j-1,k)+v(i,j  ,k)) - b3*(v(i,j-2,k)+v(i,j+1,k))
          fp1 = b1*(v(i,j  ,k)+v(i,j+1,k)) - b3*(v(i,j-1,k)+v(i,j+2,k))
          fp3 = b1*(v(i,j+1,k)+v(i,j+2,k)) - b3*(v(i,j  ,k)+v(i,j+3,k))
          cy = a1*(fp1*(v(i,j,k)+v(i,j+1,k)) - fm1*(v(i,j-1,k)+v(i,j,k))) &
             - a3*(fp3*(v(i,j,k)+v(i,j+3,k)) - fm3*(v(i,j-3,k)+v(i,j,k)))
          cy = 0.5_rp*cy/hf(j)
          ! --- z: h*w interpolated in y at z-faces k-2, k-1, k, k+1
          fm3 = b1*(hc(j)*w(i,j,k-2)+hc(j+1)*w(i,j+1,k-2)) - b3*(hc(j-1)*w(i,j-1,k-2)+hc(j+2)*w(i,j+2,k-2))
          fm1 = b1*(hc(j)*w(i,j,k-1)+hc(j+1)*w(i,j+1,k-1)) - b3*(hc(j-1)*w(i,j-1,k-1)+hc(j+2)*w(i,j+2,k-1))
          fp1 = b1*(hc(j)*w(i,j,k  )+hc(j+1)*w(i,j+1,k  )) - b3*(hc(j-1)*w(i,j-1,k  )+hc(j+2)*w(i,j+2,k  ))
          fp3 = b1*(hc(j)*w(i,j,k+1)+hc(j+1)*w(i,j+1,k+1)) - b3*(hc(j-1)*w(i,j-1,k+1)+hc(j+2)*w(i,j+2,k+1))
          cz = a1*(fp1*(v(i,j,k)+v(i,j,k+1)) - fm1*(v(i,j,k-1)+v(i,j,k))) &
             - a3*(fp3*(v(i,j,k)+v(i,j,k+3)) - fm3*(v(i,j,k-3)+v(i,j,k)))
          cz = 0.5_rp*cz*idz/hf(j)
          ! --- viscous
          vl = 0._rp
          !$acc loop seq
          do m = -nbmax, nbmax
            vl = vl + lyv(m,j)*v(i,j+m,k)
          end do
          lap = (l0*v(i,j,k) + l1*(v(i+1,j,k)+v(i-1,j,k)) + l2*(v(i+2,j,k)+v(i-2,j,k)) &
                 + l3*(v(i+3,j,k)+v(i-3,j,k)))*idx2 &
              + (l0*v(i,j,k) + l1*(v(i,j,k+1)+v(i,j,k-1)) + l2*(v(i,j,k+2)+v(i,j,k-2)) &
                 + l3*(v(i,j,k+3)+v(i,j,k-3)))*idz2 + yvis*vl
          rn = -(cx+cy+cz) + nu*lap
          if (fused) then
            gp = 0._rp
            !$acc loop seq
            do m = -nbmax, nbmax
              gp = gp + gpt(m,j)*p(i,j+m,k)
            end do
            rv(i,j,k) = v(i,j,k) + gdt*rn + zdt*rvo(i,j,k) + cexp*vl - pfac*gp
            rvo(i,j,k) = rn
          else
            rv(i,j,k) = rn
          end if
        end do
      end do
    end do
    !
    !=========================== w-equation (x-centre i, y-centre j, z-face k)
    !$acc parallel loop gang vector collapse(2) default(present) private(cx,cy,cz,vl,vb,lap,rn,gp,fm3,fm1,fp1,fp3)
    do j = 1, ny_
      do i = 1, nxl_
        !$acc loop seq
        do k = 1, nzl_
          ! --- x: u interpolated in z at x-faces i-2, i-1, i, i+1
          fm3 = b1*(u(i-2,j,k)+u(i-2,j,k+1)) - b3*(u(i-2,j,k-1)+u(i-2,j,k+2))
          fm1 = b1*(u(i-1,j,k)+u(i-1,j,k+1)) - b3*(u(i-1,j,k-1)+u(i-1,j,k+2))
          fp1 = b1*(u(i  ,j,k)+u(i  ,j,k+1)) - b3*(u(i  ,j,k-1)+u(i  ,j,k+2))
          fp3 = b1*(u(i+1,j,k)+u(i+1,j,k+1)) - b3*(u(i+1,j,k-1)+u(i+1,j,k+2))
          cx = a1*(fp1*(w(i,j,k)+w(i+1,j,k)) - fm1*(w(i-1,j,k)+w(i,j,k))) &
             - a3*(fp3*(w(i,j,k)+w(i+3,j,k)) - fm3*(w(i-3,j,k)+w(i,j,k)))
          cx = 0.5_rp*cx*idx
          ! --- y: v interpolated in z at y-faces j-2, j-1, j, j+1
          fm3 = b1*(v(i,j-2,k)+v(i,j-2,k+1)) - b3*(v(i,j-2,k-1)+v(i,j-2,k+2))
          fm1 = b1*(v(i,j-1,k)+v(i,j-1,k+1)) - b3*(v(i,j-1,k-1)+v(i,j-1,k+2))
          fp1 = b1*(v(i,j  ,k)+v(i,j  ,k+1)) - b3*(v(i,j  ,k-1)+v(i,j  ,k+2))
          fp3 = b1*(v(i,j+1,k)+v(i,j+1,k+1)) - b3*(v(i,j+1,k-1)+v(i,j+1,k+2))
          cy = a1*(fp1*(w(i,j,k)+w(i,j+1,k)) - fm1*(w(i,j-1,k)+w(i,j,k))) &
             - a3*(fp3*(w(i,j,k)+w(i,j+3,k)) - fm3*(w(i,j-3,k)+w(i,j,k)))
          cy = 0.5_rp*cy/hc(j)
          ! --- z: w interpolated in z at z-centres k-1, k, k+1, k+2
          fm3 = b1*(w(i,j,k-2)+w(i,j,k-1)) - b3*(w(i,j,k-3)+w(i,j,k  ))
          fm1 = b1*(w(i,j,k-1)+w(i,j,k  )) - b3*(w(i,j,k-2)+w(i,j,k+1))
          fp1 = b1*(w(i,j,k  )+w(i,j,k+1)) - b3*(w(i,j,k-1)+w(i,j,k+2))
          fp3 = b1*(w(i,j,k+1)+w(i,j,k+2)) - b3*(w(i,j,k  )+w(i,j,k+3))
          cz = a1*(fp1*(w(i,j,k)+w(i,j,k+1)) - fm1*(w(i,j,k-1)+w(i,j,k))) &
             - a3*(fp3*(w(i,j,k)+w(i,j,k+3)) - fm3*(w(i,j,k-3)+w(i,j,k)))
          cz = 0.5_rp*cz*idz
          ! --- viscous (spanwise wall velocity = 0)
          vl = 0._rp
          !$acc loop seq
          do m = -nbmax, nbmax
            vl = vl + lyu(m,j)*w(i,j+m,k)
          end do
          lap = (l0*w(i,j,k) + l1*(w(i+1,j,k)+w(i-1,j,k)) + l2*(w(i+2,j,k)+w(i-2,j,k)) &
                 + l3*(w(i+3,j,k)+w(i-3,j,k)))*idx2 &
              + (l0*w(i,j,k) + l1*(w(i,j,k+1)+w(i,j,k-1)) + l2*(w(i,j,k+2)+w(i,j,k-2)) &
                 + l3*(w(i,j,k+3)+w(i,j,k-3)))*idz2 + yvis*vl
          rn = -(cx+cy+cz) + nu*lap
          if (fused) then
            rw(i,j,k) = w(i,j,k) + gdt*rn + zdt*rwo(i,j,k) + cexp*vl &
                      - pgz*(a1*(p(i,j,k+1)-p(i,j,k)) - a3*(p(i,j,k+2)-p(i,j,k-1)))
            rwo(i,j,k) = rn
          else
            rw(i,j,k) = rn
          end if
        end do
      end do
    end do
  end subroutine mom_core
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
  ! divergence at cell centres (times fac), written into a y-pencil array
  !---------------------------------------------------------------------
  subroutine divergence(u, v, w, dvt, dx, dz, fac, d)
    real(rp), intent(in), dimension(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng) :: u, v, w
    real(rp), intent(in)  :: dvt(-nbmax:nbmax,1:ny), dx, dz, fac
    real(rp), intent(out) :: d(nxl, ny, nzl)
    integer  :: i, j, k, m, nxl_, nzl_, ny_
    real(rp) :: idx, idz, s
    nxl_ = nxl; nzl_ = nzl; ny_ = ny
    idx = 1/dx; idz = 1/dz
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
  ! projection step  u = u - fac*grad(p)   (p needs x/z halos)
  !---------------------------------------------------------------------
  subroutine correct_vel(u, v, w, p, gpt, dx, dz, fac)
    real(rp), intent(inout), dimension(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng) :: u, v, w
    real(rp), intent(in) :: p(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    real(rp), intent(in) :: gpt(-nbmax:nbmax,0:ny), dx, dz, fac
    integer  :: i, j, k, m, nxl_, nzl_, ny_
    real(rp) :: fx, fz, s
    nxl_ = nxl; nzl_ = nzl; ny_ = ny
    fx = fac/dx; fz = fac/dz
    !$acc parallel loop collapse(3) default(present) private(s)
    do k = 1, nzl_
      do j = 1, ny_
        do i = 1, nxl_
          u(i,j,k) = u(i,j,k) - fx*(a1*(p(i+1,j,k)-p(i,j,k)) - a3*(p(i+2,j,k)-p(i-1,j,k)))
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
end module mod_rhs
