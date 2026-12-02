!-----------------------------------------------------------------------
!  stag4dns -- DNS of incompressible wall-bounded flow (channel/Couette)
!
!  * 4th-order kinetic-energy-preserving staggered finite differences
!    (Morinishi et al. 1998) in x, z (uniform, periodic) and in y
!    (tanh-stretched, mapped/Jacobian form, no-slip walls)
!  * exact projection: direct FFT (x,z) + banded (y) Poisson solver
!  * low-storage 3-stage RK3 (Wray), adaptive time step; wall-normal
!    diffusion explicit or Crank-Nicolson (incremental projection)
!  * constant flow rate or constant pressure gradient forcing
!  * optional passive scalar (same 4th-order conservative discretisation)
!  * MPI 2D pencil decomposition, OpenACC offload, cuFFT/FFTW
!-----------------------------------------------------------------------
program stag4dns
  use mpi
  use mod_types
  use mod_param
  use mod_decomp, only: decomp_init, decomp_finalize, myid, nxl, nzl, ioff, koff, jlo, jhi, &
                        halo_xz, abort_run, p1d => p1, p2d => p2, nproc
  use mod_grid
  use mod_poisson
  use mod_rhs
  use mod_implicit
  use mod_scalar
  use mod_diag
  use mod_io
  use mod_timer
  implicit none
  real(rp), allocatable, dimension(:,:,:) :: u, v, w, p, ru, rv, rw, ruo, rvo, rwo, py
  real(rp), allocatable :: prof(:,:), pstat(:,:)
  real(rp), allocatable, dimension(:,:,:) :: sc, rs, rso      ! passive scalar
  real(rp), allocatable :: profs(:,:), sstat(:,:)
  real(rp) :: time, dt, dt_conv, dt_visc, ub, e, ep, dmax, fx, dpdx_eff, alpha, tau_w, retau
  real(rp) :: dudy_b, dudy_t, wt0, wt1, yvis, cvis, csc, sbulk, svar, dsdy_b, dsdy_t, nu_max
  real(rp), parameter :: gam(3) = [8._rp/15, 5._rp/12, 3._rp/4], zet(3) = [0._rp, -17._rp/60, -5._rp/12]
  integer :: istep, istep0, s, ierr, ilog, ilogs, nstat_samples
  logical :: done, sc_found
  !
  call MPI_Init(ierr)
  call read_input('input.nml')
  timers_on = timers
  call decomp_init(nx, ny, nz, p1, p2)
  call grid_init()
  call poisson_init()
  !
  allocate(u  (1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng), v  (1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng), &
           w  (1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng), p  (1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng), &
           ru (1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng), rv (1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng), &
           rw (1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng), ruo(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng), &
           rvo(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng), rwo(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng), &
           py(nxl, ny, nzl), prof(ny, nprof), pstat(ny, nprof))
  u = 0; v = 0; w = 0; p = 0; ru = 0; rv = 0; rw = 0; ruo = 0; rvo = 0; rwo = 0; py = 0
  pstat = 0; nstat_samples = 0
  !$acc enter data copyin(u, v, w, p, ru, rv, rw, ruo, rvo, rwo, py)
  if (scalar) then
    allocate(sc (1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng), rs(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng), &
             rso(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng), profs(ny, nprof_s), sstat(ny, nprof_s))
    sc = 0; rs = 0; rso = 0; sstat = 0
    !$acc enter data copyin(sc, rs, rso)
  end if
  !
  if (myid == 0) then
    write(*,'(a)')         ' stag4dns: 4th-order energy-conserving DNS solver'
    write(*,'(a,3i7)')     '   grid nx,ny,nz      : ', nx, ny, nz
    write(*,'(a,2i6,a,i6)')'   process grid p1,p2 : ', p1d, p2d, '   ranks:', nproc
    write(*,'(a,3es12.4)') '   domain lx,ly,lz    : ', lx, ly, lz
    write(*,'(a,2es12.4)') '   dy_min, dy_max     : ', minval(hf(0:ny)), maxval(hf(0:ny))
    write(*,'(a,es12.4)')  '   viscosity          : ', visc
    write(*,'(a,2i3)')     '   Poisson band kl,ku : ', kl_p, ku_p
    write(*,'(a,l2)')      '   implicit y-viscous : ', implicit_y
    if (scalar) write(*,'(a,es12.4,a,f9.4,a,2es11.3,a,es11.3)') '   scalar: kappa =', kappa, '  Pr =', visc/kappa, &
         '  walls:', sc_bot, sc_top, '  source:', sc_source
  end if
  !
  ! ---------------------------------------------------------------- initial field
  time = 0; istep0 = 0
  if (restart) then
    call read_header('restart.hdr', istep0, time)
    call read_field('restart_u.bin', u); call read_field('restart_v.bin', v)
    call read_field('restart_w.bin', w); call read_field('restart_p.bin', p)
    if (scalar) then
      inquire(file='restart_s.bin', exist=sc_found)
      if (sc_found) then
        call read_field('restart_s.bin', sc)
      else                       ! start a scalar on an existing velocity field
        if (myid == 0) write(*,'(a)') ' restart_s.bin not found: scalar initialised from sc_init'
        call init_scalar()
        !$acc update device(sc)
      end if
    end if
    if (myid == 0) write(*,'(a,i9,a,es14.6)') ' restarted from step ', istep0, '  time ', time
  else
    call init_fields()
    !$acc update device(u, v, w)
    ! make the initial field discretely divergence free
    call update_bcs(u, v, w, uwall_bot, uwall_top)
    call project(1._rp)
    !$acc kernels default(present)
    p(:,:,:) = 0._rp
    !$acc end kernels
    if (scalar) then
      call init_scalar()
      !$acc update device(sc)
    end if
  end if
  call update_bcs(u, v, w, uwall_bot, uwall_top)
  if (scalar) call update_bcs_s(sc, sc_bot, sc_top)
  fx = 0
  if (trim(forcing) == 'cpg') fx = bforce
  yvis = 1._rp
  if (implicit_y) yvis = 0._rp
  !
  if (myid == 0) then
    open(newunit=ilog, file='log.out', status='replace', action='write')
    write(ilog,'(a)') '# step  time  dt  u_bulk  -dp/dx  Re_tau  max|div|  E_kin  E_pert'
    if (scalar) then
      open(newunit=ilogs, file='log_scalar.out', status='replace', action='write')
      write(ilogs,'(a)') '# step  time  <theta>(volume)  dtheta/dy(bottom)  dtheta/dy(top)  0.5<theta''^2>'
    end if
  end if
  !
  ! ---------------------------------------------------------------- time loop
  dt = dt_fixed
  dpdx_eff = fx
  wt0 = MPI_Wtime()
  done = .false.
  istep = istep0
  do while (.not. done)
    istep = istep + 1
    call tic('step')
    if (dt_fixed <= 0) then
      call tic('dt')
      nu_max = visc
      if (scalar) nu_max = max(visc, kappa)
      call compute_dt(u, v, w, hc, hf, dx, dz, nu_max, lam_y_max, cfl, implicit_y, dt_conv, dt_visc)
      dt = min(dt_conv, dt_visc)
      call toc('dt')
    end if
    do s = 1, 3
      call tic('rhs')
      call momentum_rhs(u, v, w, ru, rv, rw, hc, hf, lyu, lyu_bc, lyv, dx, dz, visc, fx, &
                        uwall_bot, uwall_top, yvis)
      call toc('rhs')
      alpha = gam(s) + zet(s)
      ! scalar: advanced with the velocity of the same substage (before it is updated)
      if (scalar) then
        call tic('scalar')
        call scalar_rhs(u, v, w, sc, rs, hc, lyu, lyu_bc, dx, dz, kappa, sc_source, sc_bot, sc_top, yvis)
        if (implicit_y) then
          csc = 0.5_rp*alpha*dt*kappa
          call cn_rhs_s(sc, rs, rso, lyu, lyu_bc, gam(s)*dt, zet(s)*dt, csc, sc_bot, sc_top)
          call helmholtz_y(sc, lyu, 1, ny, 1, ny, csc, band_wk)
        else
          call rk_update_s(gam(s), zet(s))
        end if
        call update_bcs_s(sc, sc_bot, sc_top)
        call toc('scalar')
      end if
      call tic('rk_update')
      if (implicit_y) then
        cvis = 0.5_rp*alpha*dt*visc
        call cn_rhs(u, v, w, ru, rv, rw, ruo, rvo, rwo, lyu, lyu_bc, lyv, gam(s)*dt, zet(s)*dt, cvis, &
                    uwall_bot, uwall_top)
        call toc('rk_update')
        ! incremental pressure correction: old pressure gradient in the predictor
        call tic('implicit_y')
        call correct_vel(u, v, w, p, gpt, dx, dz, alpha*dt)
        call helmholtz_y(u, lyu, 1,  ny, 1, ny,   cvis, band_wk)
        call helmholtz_y(w, lyu, 1,  ny, 1, ny,   cvis, band_wk)
        call helmholtz_y(v, lyv, 0,  ny, 1, ny-1, cvis, band_wk)
        call toc('implicit_y')
      else
        call rk_update(gam(s), zet(s))
        call toc('rk_update')
      end if
      call update_bcs(u, v, w, uwall_bot, uwall_top)
      call tic('projection')
      if (implicit_y) then
        call project_incremental(alpha*dt)
      else
        call project(alpha*dt)
      end if
      call toc('projection')
      if (trim(forcing) == 'cfr') then
        call tic('cfr_forcing')
        ub = bulk_velocity(u, hc)
        call shift_u(ubulk - ub)
        dpdx_eff = (ubulk - ub)/(alpha*dt)
        call toc('cfr_forcing')
      end if
      call update_bcs(u, v, w, uwall_bot, uwall_top)
    end do
    call toc('step')
    time = time + dt
    done = (istep - istep0 >= nsteps) .or. (time >= tend)
    !
    if (mod(istep, nlog) == 0 .or. done) then
      call tic('diagnostics')
      ub = bulk_velocity(u, hc)
      e  = kinetic_energy(u, v, w, hc, hf)
      call divergence(u, v, w, dvt, dx, dz, 1._rp, py)
      dmax = max_divergence(py)
      call plane_profiles(u, v, w, prof)
      call wall_shear(prof, dudy_b, dudy_t)
      ep = perturbation_energy(u, v, w, hc, hf, prof)
      tau_w = 0.5_rp*visc*(abs(dudy_b) + abs(dudy_t))
      retau = sqrt(tau_w)*0.5_rp*ly/visc
      if (myid == 0) then
        write(ilog,'(i9,8es15.7)') istep, time, dt, ub, dpdx_eff, retau, dmax, e, ep
        flush(ilog)
        write(*,'(a,i8,a,es11.4,a,es10.3,a,f9.5,a,f9.3,a,es9.2,a,es11.4)') ' step', istep, ' t=', time, &
             ' dt=', dt, ' ub=', ub, ' Re_tau=', retau, ' div=', dmax, ' E=', e
      end if
      if (e /= e .or. e > 1.e10_rp) call abort_run('simulation diverged')
      if (scalar) then
        call scalar_profiles(u, v, w, sc, profs)
        svar = scalar_variance(sc, hc, profs)
        sbulk = sum(hc(1:ny)*profs(:,1))/sum(hc(1:ny))
        call wall_grad(profs(:,1), sc_bot, sc_top, dsdy_b, dsdy_t)
        if (myid == 0) then
          write(ilogs,'(i9,5es16.8)') istep, time, sbulk, dsdy_b, dsdy_t, svar
          flush(ilogs)
        end if
        if (svar /= svar) call abort_run('scalar diverged')
      end if
      call toc('diagnostics')
    end if
    if (mod(istep, nstat) == 0 .and. time >= tstat_start) then
      call tic('statistics')
      call plane_profiles(u, v, w, prof)
      pstat = pstat + prof; nstat_samples = nstat_samples + 1
      if (scalar) then
        call scalar_profiles(u, v, w, sc, profs)
        sstat = sstat + profs
      end if
      call toc('statistics')
    end if
    if (mod(istep, nrestart) == 0 .or. done) then
      call tic('io')
      call write_restart()
      call toc('io')
    end if
  end do
  wt1 = MPI_Wtime()
  if (myid == 0) then
    write(*,'(a,es12.4,a)') ' wall time per step: ', (wt1-wt0)/max(istep-istep0,1), ' s'
    write(*,'(a,es12.4,a)') ' wall time per step per grid point: ', &
         (wt1-wt0)/max(istep-istep0,1)/(real(nx,rp)*ny*nz), ' s'
    close(ilog)
    if (scalar) close(ilogs)
  end if
  if (nstat_samples > 0) call write_stats()
  call timer_report(istep-istep0, MPI_COMM_WORLD)
  !
  !$acc exit data delete(u, v, w, p, ru, rv, rw, ruo, rvo, rwo, py)
  if (scalar) then
    !$acc exit data delete(sc, rs, rso)
  end if
  call poisson_finalize()
  call grid_finalize()
  call decomp_finalize()
  call MPI_Finalize(ierr)
  !
contains
  !
  subroutine rk_update(g, z)
    real(rp), intent(in) :: g, z
    integer :: i, j, k, nxl_, nzl_, ny_
    real(rp) :: gdt, zdt
    nxl_ = nxl; nzl_ = nzl; ny_ = ny
    gdt = g*dt; zdt = z*dt
    !$acc parallel loop collapse(3) default(present)
    do k = 1, nzl_
      do j = 1, ny_
        do i = 1, nxl_
          u(i,j,k) = u(i,j,k) + gdt*ru(i,j,k) + zdt*ruo(i,j,k)
          w(i,j,k) = w(i,j,k) + gdt*rw(i,j,k) + zdt*rwo(i,j,k)
          ruo(i,j,k) = ru(i,j,k)
          rwo(i,j,k) = rw(i,j,k)
          if (j < ny_) then
            v(i,j,k) = v(i,j,k) + gdt*rv(i,j,k) + zdt*rvo(i,j,k)
            rvo(i,j,k) = rv(i,j,k)
          end if
        end do
      end do
    end do
  end subroutine rk_update
  !
  subroutine rk_update_s(g, z)
    real(rp), intent(in) :: g, z
    integer :: i, j, k, nxl_, nzl_, ny_
    real(rp) :: gdt, zdt
    nxl_ = nxl; nzl_ = nzl; ny_ = ny
    gdt = g*dt; zdt = z*dt
    !$acc parallel loop collapse(3) default(present)
    do k = 1, nzl_
      do j = 1, ny_
        do i = 1, nxl_
          sc(i,j,k) = sc(i,j,k) + gdt*rs(i,j,k) + zdt*rso(i,j,k)
          rso(i,j,k) = rs(i,j,k)
        end do
      end do
    end do
  end subroutine rk_update_s
  !
  ! wall-normal gradient of a mean profile at both walls (4th-order one-sided)
  subroutine wall_grad(pr, vb, vt, db, dt_)
    real(rp), intent(in)  :: pr(ny), vb, vt
    real(rp), intent(out) :: db, dt_
    integer :: n
    db  = gw_bot(0)*vb
    dt_ = gw_top(0)*vt
    do n = 1, nbmax
      db  = db  + gw_bot(n)*pr(n)
      dt_ = dt_ + gw_top(n)*pr(ny+1-n)
    end do
  end subroutine wall_grad
  !
  ! initial scalar: 'linear' between the wall values, 'zero', or 'mode':
  ! sc_amp * Re[ that(y) exp(i alpha x) ] from scmode.dat (tools/os_scalar.py)
  ! (+ sc_noise * random, vanishing at the walls)
  subroutine init_scalar()
    integer :: i, j, k, ig, kg, iu, n, ncoef, ios
    real(rp) :: yb, alpha_m, cr, ci, x, xi
    real(rp), allocatable :: c4(:,:)
    complex(rp) :: th, dum
    if (trim(sc_init) == 'mode') then
      open(newunit=iu, file='scmode.dat', status='old', action='read', iostat=ios)
      if (ios /= 0) call abort_run("sc_init='mode' needs scmode.dat (tools/os_scalar.py)")
      read(iu,*) alpha_m, cr, ci, ncoef
      allocate(c4(4,0:ncoef))
      do n = 0, ncoef
        read(iu,*) c4(:,n)
      end do
      close(iu)
      if (myid == 0) write(*,'(a,f8.4,a,2f12.8)') ' scalar mode: alpha =', alpha_m, '  c =', cr, ci
    end if
    do k = 1, nzl
      kg = koff + k
      do j = 1, ny
        yb = yc(j)/ly
        do i = 1, nxl
          ig = ioff + i
          select case (trim(sc_init))
          case ('linear')
            sc(i,j,k) = sc_bot + (sc_top - sc_bot)*yb
          case ('mode')
            xi = yc(j)/(0.5_rp*ly) - 1._rp
            x  = (ig-0.5_rp)*dx
            call cheb_eval(xi, c4, ncoef, th, dum)
            sc(i,j,k) = sc_bot + (sc_top - sc_bot)*yb + &
                        sc_amp*real(th*cmplx(cos(alpha_m*x), sin(alpha_m*x), rp), rp)
          case default
            sc(i,j,k) = 0._rp
          end select
          sc(i,j,k) = sc(i,j,k) + sc_noise*4*yb*(1-yb)*rnd(ig, j, kg, 4)
        end do
      end do
    end do
  end subroutine init_scalar
  !
  ! solve Lap(phi) = div(u*)/fac, u = u* - fac*grad(phi); p <- phi
  subroutine project(fac)
    real(rp), intent(in) :: fac
    integer :: i, j, k, nxl_, nzl_, ny_
    nxl_ = nxl; nzl_ = nzl; ny_ = ny
    call tic('proj:divergence')
    call divergence(u, v, w, dvt, dx, dz, 1._rp/fac, py)
    call toc('proj:divergence')
    call poisson_solve(py)
    call tic('proj:correct')
    !$acc parallel loop collapse(3) default(present)
    do k = 1, nzl_
      do j = 1, ny_
        do i = 1, nxl_
          p(i,j,k) = py(i,j,k)
        end do
      end do
    end do
    call halo_xz(p)
    call correct_vel(u, v, w, p, gpt, dx, dz, fac)
    call toc('proj:correct')
  end subroutine project
  !
  ! incremental version: solve for phi = p(new) - p(old), u = u* - fac*grad(phi), p = p + phi
  ! (ru, no longer needed after cn_rhs, holds phi with halos)
  subroutine project_incremental(fac)
    real(rp), intent(in) :: fac
    integer :: i, j, k, nxl_, nzl_, ny_
    nxl_ = nxl; nzl_ = nzl; ny_ = ny
    call tic('proj:divergence')
    call divergence(u, v, w, dvt, dx, dz, 1._rp/fac, py)
    call toc('proj:divergence')
    call poisson_solve(py)
    call tic('proj:correct')
    !$acc parallel loop collapse(3) default(present)
    do k = 1, nzl_
      do j = 1, ny_
        do i = 1, nxl_
          ru(i,j,k) = py(i,j,k)
          p(i,j,k)  = p(i,j,k) + py(i,j,k)
        end do
      end do
    end do
    call halo_xz(ru)
    call halo_xz(p)
    call correct_vel(u, v, w, ru, gpt, dx, dz, fac)
    call toc('proj:correct')
  end subroutine project_incremental
  !
  subroutine shift_u(du)
    real(rp), intent(in) :: du
    integer :: i, j, k, nxl_, nzl_, ny_
    nxl_ = nxl; nzl_ = nzl; ny_ = ny
    !$acc parallel loop collapse(3) default(present)
    do k = 1, nzl_
      do j = 1, ny_
        do i = 1, nxl_
          u(i,j,k) = u(i,j,k) + du
        end do
      end do
    end do
  end subroutine shift_u
  !
  subroutine wall_shear(pr, db, dt_)
    real(rp), intent(in)  :: pr(ny, nprof)
    real(rp), intent(out) :: db, dt_
    integer :: n
    db  = gw_bot(0)*uwall_bot
    dt_ = gw_top(0)*uwall_top
    do n = 1, nbmax
      db  = db  + gw_bot(n)*pr(n, 1)
      dt_ = dt_ + gw_top(n)*pr(ny+1-n, 1)
    end do
  end subroutine wall_shear
  !
  ! deterministic, decomposition-independent pseudo-random number in [-0.5,0.5]
  pure function rnd(ig, j, kg, comp) result(r)
    integer, intent(in) :: ig, j, kg, comp
    real(rp) :: r, t
    t = sin(real(ig,rp)*12.9898_rp + real(j,rp)*78.233_rp + real(kg,rp)*37.719_rp + real(comp,rp)*4.581_rp)
    t = t*43758.5453_rp
    r = t - floor(t) - 0.5_rp
  end function rnd
  !
  subroutine init_fields()
    integer :: i, j, k, ig, kg
    real(rp) :: eta, ybar, amp, scale
    if (trim(init_type) == 'tswave') then
      call init_tswave()
      return
    end if
    select case (trim(init_type))
    case ('poiseuille')
      scale = ubulk
    case ('couette')
      scale = max(abs(uwall_top - uwall_bot), 1.e-12_rp)
    case default
      scale = 1._rp
    end select
    amp = noise*scale
    do k = 1, nzl
      kg = koff + k
      do j = 1, ny
        ybar = yc(j)/ly
        do i = 1, nxl
          ig = ioff + i
          select case (trim(init_type))
          case ('poiseuille')
            u(i,j,k) = 6*ubulk*ybar*(1-ybar)
          case ('couette')
            u(i,j,k) = uwall_bot + (uwall_top-uwall_bot)*ybar
          case default
            u(i,j,k) = 0
          end select
          eta = 4*ybar*(1-ybar)
          u(i,j,k) = u(i,j,k) + amp*eta*rnd(ig, j, kg, 1)
          w(i,j,k) = amp*eta*rnd(ig, j, kg, 3)
          if (j < ny) then
            eta = 4*(yf(j)/ly)*(1-yf(j)/ly)
            v(i,j,k) = amp*eta*rnd(ig, j, kg, 2)
          end if
        end do
      end do
    end do
    v(:, 0, :) = 0; v(:, ny, :) = 0
  end subroutine init_fields
  !
  ! Tollmien-Schlichting wave: laminar Poiseuille flow with centre-line velocity 1
  ! (half height ly/2) + ts_amp * Orr-Sommerfeld eigenmode from tools/os_tswave.py
  subroutine init_tswave()
    integer :: iu, n, ncoef, i, j, k, ig, ios
    integer, parameter :: i0 = 1
    real(rp) :: alpha_ts, cr, ci, x, xi, h
    real(rp), allocatable :: c4(:,:)
    complex(rp) :: vh, uh, ph
    if (ts_amp == 0._rp) then      ! laminar Poiseuille base flow only (centre-line velocity 1)
      do k = 1, nzl
        do j = 1, ny
          xi = yc(j)/(0.5_rp*ly) - 1._rp
          u(i0:nxl,j,k) = 1._rp - xi**2
        end do
      end do
      w = 0; v = 0
      return
    end if
    open(newunit=iu, file='tswave.dat', status='old', action='read', iostat=ios)
    if (ios /= 0) call abort_run('init_type=tswave needs tswave.dat (tools/os_tswave.py)')
    read(iu,*) alpha_ts, cr, ci, ncoef
    allocate(c4(4, 0:ncoef))
    do n = 0, ncoef
      read(iu,*) c4(:,n)
    end do
    close(iu)
    if (myid == 0) write(*,'(a,f8.4,a,2f12.8)') ' TS wave: alpha =', alpha_ts, '  c (Orr-Sommerfeld) =', cr, ci
    h = 0.5_rp*ly
    do k = 1, nzl
      do j = 1, ny
        do i = 1, nxl
          ig = ioff + i
          ! u at (x-face, y-centre)
          xi = yc(j)/h - 1._rp
          x  = ig*dx
          call cheb_eval(xi, c4, ncoef, vh, uh)
          ph = cmplx(cos(alpha_ts*x), sin(alpha_ts*x), rp)
          u(i,j,k) = (1._rp - xi**2) + ts_amp*real(uh*ph, rp)
          w(i,j,k) = 0._rp
          ! v at (x-centre, y-face)
          if (j < ny) then
            xi = yf(j)/h - 1._rp
            x  = (ig-0.5_rp)*dx
            call cheb_eval(xi, c4, ncoef, vh, uh)
            ph = cmplx(cos(alpha_ts*x), sin(alpha_ts*x), rp)
            v(i,j,k) = ts_amp*real(vh*ph, rp)
          end if
        end do
      end do
    end do
    v(:, 0, :) = 0; v(:, ny, :) = 0
  end subroutine init_tswave
  !
  ! evaluate the Chebyshev series of vhat and uhat at xx in [-1,1]
  subroutine cheb_eval(xx, c4, ncoef, vv, uu)
      integer,  intent(in) :: ncoef
      real(rp), intent(in) :: xx, c4(4,0:ncoef)
      complex(rp), intent(out) :: vv, uu
      real(rp) :: t0, t1, t2
      integer :: m
      t0 = 1._rp; t1 = xx
      vv = cmplx(c4(1,0), c4(2,0), rp)*t0; uu = cmplx(c4(3,0), c4(4,0), rp)*t0
      do m = 1, ncoef
        if (m == 1) then
          t2 = t1
        else
          t2 = 2*xx*t1 - t0; t0 = t1; t1 = t2
        end if
        vv = vv + cmplx(c4(1,m), c4(2,m), rp)*t2
        uu = uu + cmplx(c4(3,m), c4(4,m), rp)*t2
      end do
  end subroutine cheb_eval
  !
  subroutine write_restart()
    call write_field('restart_u.bin', u); call write_field('restart_v.bin', v)
    call write_field('restart_w.bin', w); call write_field('restart_p.bin', p)
    if (scalar) call write_field('restart_s.bin', sc)
    call write_header('restart.hdr', istep, time)
  end subroutine write_restart
  !
  subroutine write_stats()
    integer :: iu, j
    real(rp) :: m(ny, nprof), utau, yplus, db, dt_
    m = pstat/nstat_samples
    call wall_shear(m, db, dt_)
    utau = sqrt(0.5_rp*visc*(abs(db)+abs(dt_)))
    if (myid == 0) then
      open(newunit=iu, file='stats.out', status='replace', action='write')
      write(iu,'(a,i8,a,es14.6,a,es14.6)') '# samples: ', nstat_samples, '   u_tau: ', utau, &
           '   Re_tau: ', utau*0.5_rp*ly/visc
      write(iu,'(a)') '# yc  y+  <u>  u_rms  w_rms  <uv>(cell centre, total)  yf  <v>  v_rms'
      do j = 1, ny
        yplus = min(yc(j), ly-yc(j))*utau/visc
        write(iu,'(9es16.8)') yc(j), yplus, m(j,1), sqrt(max(m(j,4)-m(j,1)**2,0._rp)), &
             sqrt(max(m(j,6)-m(j,3)**2,0._rp)), m(j,7), yf(j), m(j,2), sqrt(max(m(j,5)-m(j,2)**2,0._rp))
      end do
      close(iu)
    end if
    if (scalar) call write_stats_scalar(m, utau)
  end subroutine write_stats
  !
  subroutine write_stats_scalar(m, utau)
    real(rp), intent(in) :: m(ny, nprof), utau
    real(rp) :: ms(ny, nprof_s), db, dt_, yplus, vc
    integer :: iu, j
    ms = sstat/nstat_samples
    call wall_grad(ms(:,1), sc_bot, sc_top, db, dt_)
    if (myid == 0) then
      open(newunit=iu, file='stats_scalar.out', status='replace', action='write')
      write(iu,'(a,i8,a,2es14.6)') '# samples: ', nstat_samples, '   d<theta>/dy at bottom, top wall: ', db, dt_
      write(iu,'(a)') '# yc  y+  <theta>  theta_rms  <v''theta''>  <u''theta''>  <w''theta''>'
      do j = 1, ny
        yplus = min(yc(j), ly-yc(j))*utau/visc
        vc = 0.5_rp*m(j,2)                      ! <v> at the centre (v = 0 at the bottom wall)
        if (j > 1) vc = vc + 0.5_rp*m(j-1,2)
        write(iu,'(7es16.8)') yc(j), yplus, ms(j,1), sqrt(max(ms(j,2)-ms(j,1)**2,0._rp)), &
             ms(j,3) - vc*ms(j,1), ms(j,4) - m(j,1)*ms(j,1), ms(j,5) - m(j,3)*ms(j,1)
      end do
      close(iu)
    end if
  end subroutine write_stats_scalar
end program stag4dns
