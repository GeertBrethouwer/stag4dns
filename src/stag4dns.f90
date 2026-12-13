!-----------------------------------------------------------------------
!  stag4dns -- DNS of incompressible wall-bounded flow (channel/Couette)
!              with scalars (passive or active, Boussinesq)
!
!  * 4th-order kinetic-energy-preserving staggered finite differences
!    (Morinishi et al. 1998) in x, z (uniform, periodic) and in y
!    (stretched, mapped/Jacobian form, no-slip walls at y = -1, +1)
!  * exact projection: direct FFT (x,z) + banded (y) Poisson solver
!  * low-storage RK3 (3 or 4 stages); wall-normal diffusion explicit or
!    theta-method (velocity with incremental pressure correction)
!  * input (input.nml) and output (data/log.dat, data/stats.dat) in the
!    format of HiCHAN (github.com/GeertBrethouwer/hichan)
!  * MPI 2D pencil decomposition, OpenACC offload, cuFFT/FFTW
!-----------------------------------------------------------------------
program stag4dns
  use mpi
  use mod_types
  use mod_param, ny_pts => ny
  use mod_decomp, only: decomp_init, decomp_finalize, myid, nxl, nzl, ioff, koff, jlo, jhi, ny, &
                        halo_xz, halo_xz2, halo_xzn, halo_bufs, abort_run, p1d => p1, p2d => p2, nproc, comm_cart
  use mod_grid
  use mod_poisson
  use mod_rhs
  use mod_implicit
  use mod_scalar
  use mod_diag
  use mod_stats
  use mod_io
  use mod_timer
  implicit none
  real(rp), allocatable, dimension(:,:,:)   :: u, v, w, p, ru, rv, rw, ruo, rvo, rwo, py
  real(rp), allocatable, dimension(:,:,:,:) :: sc, rs, rso          ! scalars (.., n)
  real(rp), allocatable :: lys(:,:,:), lysbc(:,:,:), lam_s(:)      ! per-scalar y-diffusion tables
  real(rp), allocatable :: prof(:,:)
  real(rp) :: time, dtc, ub, ekin, em, divm, fx, dpdx_app, beta, tauw, retau
  real(rp) :: gb, gt, wt0, wt1, yvis, cexp, ctot, cimp, tstep0, tlast_stat
  real(rp) :: sgb(nscal_max), sgt(nscal_max)
  integer  :: istep, istep0, s, n, ierr, ilog, itim, nsf, nst
  integer(i8) :: last_k
  logical  :: done, stop_wall
  !
  call MPI_Init(ierr)
  call MPI_Comm_rank(MPI_COMM_WORLD, n, ierr)
  call read_input(n)
  timers_on = timing; timers_sync = timing_sync
  call decomp_init(nx, ny_pts-1, nz, pdims(1), pdims(2))
  if (nscal > 0) call halo_bufs(3 + nscal)   ! u, v, w and the scalars in one z exchange (update_bcs_us)
  call grid_init()
  call poisson_init()
  call implicit_init()
  nst = rk_stages
  !
  allocate(u  (1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng), v  (1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng), &
           w  (1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng), p  (1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng), &
           ru (1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng), rv (1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng), &
           rw (1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng), ruo(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng), &
           rvo(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng), rwo(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng), &
           py(nxl, ny, nzl), prof(ny, nprof))
  allocate(sc (1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng, max(nscal,1)), &
           rs (1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng, max(nscal,1)), &
           rso(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng, max(nscal,1)), &
           lys(-nbmax:nbmax, 1:ny, max(nscal,1)), lysbc(2, 1:ny, max(nscal,1)), lam_s(max(nscal,1)))
  u = 0; v = 0; w = 0; p = 0; ru = 0; rv = 0; rw = 0; ruo = 0; rvo = 0; rwo = 0; py = 0
  sc = 0; rs = 0; rso = 0; lys = 0; lysbc = 0; lam_s = 0
  do n = 1, nscal
    call build_scalar_op(sbc_bot(n), sbc_top(n), lys(:,:,n), lysbc(:,:,n))
    lam_s(n) = maxval(sum(abs(lys(:,:,n)), dim=1))
  end do
  !$acc enter data copyin(u, v, w, p, ru, rv, rw, ruo, rvo, rwo, py, sc, rs, rso, lys, lysbc)
  !
  if (myid == 0) then
    write(*,'(a,2i6,a,i6)') '  process grid p1, p2 : ', p1d, p2d, '   ranks:', nproc
    write(*,'(a,2es12.4)')  '  dy at the wall, centre: ', hf(0), hf(ny/2)
    write(*,'(a,2i3)')      '  Poisson band kl, ku : ', kl_p, ku_p
  end if
  call make_dir(data_dir)
  call stats_init(nscal)
  !
  ! ---------------------------------------------------------------- initial field
  time = 0; istep0 = 0; dtc = dt
  if (trim(init_type) == 'restart') then
    call restart_read(restart_file, time, istep0, dtc, u, v, w, p, sc, nscal, nsf)
    call halo_xz(p)   ! the file holds the interior only: the first pressure gradient needs the halos
    if (myid == 0) write(*,'(a,a,a,i0,a,es14.6)') ' restart from ', trim(restart_file), ', step ', istep0, &
                                                  ', time ', time
    if (reset_time) then
      time = 0; istep0 = 0
    end if
    if (fixed_dt) dtc = dt
    do n = nsf+1, nscal
      if (myid == 0) write(*,'(a,i0,a)') ' scalar ', n, ' not in the restart file: initialised from sinit'
      call init_scalar(n)
    end do
    if (stats_restart .and. .not. reset_time) call stats_state_read(restart_file)
    ! a field from another code (e.g. rsconv h2s) is not discretely divergence-free with the operators of
    ! stag4dns: project it once (p = 0 then; the pressure of a stag4dns restart file is kept otherwise)
    call update_bcs(u, v, w, uwall_bot, uwall_top)
    call divergence(u, v, w, dvt, dx, dz, 1._rp, py)
    divm = max_divergence(py)
    if (divm > 1.e-8_rp) then
      if (myid == 0) write(*,'(a,es10.3,a)') ' restart field: max|div| = ', divm, ' -> projected, p = 0'
      call project(1._rp)
      !$acc kernels default(present)
      p(:,:,:) = 0._rp
      !$acc end kernels
    end if
  else
    call init_velocity()
    call update_bcs(u, v, w, uwall_bot, uwall_top)
    call project(1._rp)
    !$acc kernels default(present)
    p(:,:,:) = 0._rp
    !$acc end kernels
    do n = 1, nscal
      call init_scalar(n)
    end do
  end if
  call update_bcs(u, v, w, uwall_bot, uwall_top)
  do n = 1, nscal
    call update_bcs_s(sc(:,:,:,n), sbc_bot(n), sbc_top(n), sval_bot(n), sval_top(n), yc)
  end do
  fx = 0; if (forcing == 'cpg') fx = dpdx
  dpdx_app = fx
  yvis = merge(0._rp, 1._rp, visc_theta > 0._rp)
  !
  if (myid == 0) then
    open(newunit=ilog, file=trim(data_dir)//'/log.dat', position='append', action='write')
    write(ilog,'(a)', advance='no') '#    step          time            dt         ubulk  dpdx_applied'// &
                                    '         tau_w        Re_tau     div_max          Ekin        E_mode'
    do n = 1, nscal
      write(ilog,'(a,i0,a,i0,a)', advance='no') '      dS', n, 'dy_b      dS', n, 'dy_t'
    end do
    write(ilog,*)
    if (timing) then
      open(newunit=itim, file=trim(data_dir)//'/timing_steps.dat', position='append', action='write')
      write(itim,'(a)') '#    step          time            dt    t_step_max    t_step_min   t_step_mean'
    end if
  end if
  istep = istep0
  call log_line()
  !
  ! ---------------------------------------------------------------- time loop
  call timer_reset()   ! the timers cover the time steps only
  wt0 = MPI_Wtime()
  tlast_stat = time
  last_k = -1
  done = .false.
  do while (.not. done)
    istep = istep + 1
    tstep0 = MPI_Wtime()
    call tic('step')
    if (.not. fixed_dt) call new_dt()
    do s = 1, nst
      beta = rk_gam(s) + rk_zet(s)
      call tic('rhs')
      if (visc_theta > 0._rp) then
        ! fused: N, RK update, explicit part of the theta-method and old pressure gradient (incremental
        ! projection) -> right-hand side of the y-solves in ru, rv, rw; ruo, rvo, rwo <- N
        ctot = beta*dtc*visc; cexp = (1._rp-visc_theta)*ctot
        call momentum_rhs_imp(u, v, w, ru, rv, rw, ruo, rvo, rwo, p, gpt, hc, hf, lyu, lyu_bc, lyv, dx, dz, &
                              visc, fx, uwall_bot, uwall_top, rk_gam(s)*dtc, rk_zet(s)*dtc, cexp, ctot, beta*dtc)
        do n = 1, nscal   ! buoyancy B: rhs += gamma*dt*B, N += B
          if (ri(n) /= 0._rp) then
            call add_buoyancy(ru, rv, rw, sc(:,:,:,n), -ri(n)*rk_gam(s)*dtc*gvec)
            call add_buoyancy(ruo, rvo, rwo, sc(:,:,:,n), -ri(n)*gvec)
          end if
        end do
      else
        call momentum_rhs(u, v, w, ru, rv, rw, hc, hf, lyu, lyu_bc, lyv, dx, dz, visc, fx, &
                          uwall_bot, uwall_top, yvis)
        do n = 1, nscal
          if (ri(n) /= 0._rp) call add_buoyancy(ru, rv, rw, sc(:,:,:,n), -ri(n)*gvec)
        end do
      end if
      call toc('rhs')
      ! scalars: advanced with the velocity of the same substage (before it is updated)
      if (nscal > 0) call tic('scalars')
      do n = 1, nscal
        if (scal_theta(n) > 0._rp) then
          ! right-hand side and explicit part of the theta substage in one kernel (new value into rs),
          ! then the implicit y-solve from rs into sc
          ctot = beta*dtc*diff(n)
          call scalar_rhs(1, u, v, w, sc(:,:,:,n), rs(:,:,:,n), rso(:,:,:,n), hc, lys(:,:,n), lysbc(:,:,n), &
                          dx, dz, diff(n), ssrc_const(n), ssrc_u(n)/ubulk, sval_bot(n), sval_top(n), 0._rp, &
                          rk_gam(s)*dtc, rk_zet(s)*dtc, (1._rp-scal_theta(n))*ctot, ctot)
          call helmholtz_oop(rs(:,:,:,n), sc(:,:,:,n), lys(:,:,n), 1, ny, 1, ny, scal_theta(n)*ctot)
        else
          call scalar_rhs(0, u, v, w, sc(:,:,:,n), rs(:,:,:,n), rs(:,:,:,n), hc, lys(:,:,n), lysbc(:,:,n), &
                          dx, dz, diff(n), ssrc_const(n), ssrc_u(n)/ubulk, sval_bot(n), sval_top(n), 1._rp, &
                          0._rp, 0._rp, 0._rp, 0._rp)
          call rk_update_s(n, rk_gam(s), rk_zet(s))
        end if
        ! (halos of the scalars: with those of u, v, w after the y-solves, update_bcs_us)
      end do
      if (nscal > 0) call toc('scalars')
      if (visc_theta > 0._rp) then
        cimp = visc_theta*beta*dtc*visc
        call tic('implicit_y')
        call helmholtz_oop2(ru, rw, u, w, lyu, 1, ny, 1, ny, cimp)   ! u and w: same operator
        call helmholtz_oop(rv, v, lyv, 0, ny, 1, ny-1, cimp)
        call toc('implicit_y')
      else
        call tic('rk_update')
        call rk_update(rk_gam(s), rk_zet(s))
        call toc('rk_update')
      end if
      if (nscal > 0) then
        call update_bcs_us()
      else
        call update_bcs(u, v, w, uwall_bot, uwall_top)
      end if
      ! (constant flow rate: the shift of u is applied in the velocity correction, see cfr_shift)
      call tic('projection')
      if (visc_theta > 0._rp) then
        call project_incremental(beta*dtc, forcing == 'cfr')
      else
        call project(beta*dtc, forcing == 'cfr')
      end if
      call toc('projection')
      call update_bcs(u, v, w, uwall_bot, uwall_top)
    end do
    call toc('step')
    time = time + dtc
    ! stop: number of steps, tmax or wall-clock limit
    stop_wall = .false.
    if (myid == 0) stop_wall = (MPI_Wtime() - wt0 > wall_time_max)
    call MPI_Bcast(stop_wall, 1, MPI_LOGICAL, 0, MPI_COMM_WORLD, ierr)
    if (stop_wall .and. myid == 0) write(*,'(a)') ' stag4dns: wall-clock limit reached'
    done = (istep - istep0 >= nstep) .or. (time >= tmax - 1.e-10_rp*max(1._rp, abs(tmax))) .or. stop_wall
    !
    if (mod(istep, max(iout_log,1)) == 0 .or. done) call log_line()
    call tic('statistics')
    if (iout_stats > 0 .and. time >= tstats_start) then
      if (mod(istep, iout_stats) == 0) then
        call stats_accumulate(u, v, w, p, sc, time - max(tlast_stat, tstats_start))
        tlast_stat = time
      end if
    else
      tlast_stat = time
    end if
    if (iout_save_stats > 0) then
      if (mod(istep, iout_save_stats) == 0 .or. done) &
        call stats_write(trim(data_dir)//'/stats.dat', time, uwall_bot, uwall_top, sbc_bot, sbc_top, sval_bot, sval_top)
    end if
    call toc('statistics')
    call tic('io')
    if (iout_restart > 0) then
      if (mod(istep, iout_restart) == 0 .or. done) then
        call restart_write(trim(data_dir)//'/restart', time, istep, dtc, u, v, w, p, sc, nscal, lx, lz, &
                           grid_type, grid_alpha)
        call stats_state_write(trim(data_dir)//'/restart')
      end if
    end if
    if (sample_due()) call write_sample()
    call toc('io')
    if (timing) call timing_step()
  end do
  wt1 = MPI_Wtime()
  if (myid == 0) then
    write(*,'(a,es12.4,a)') ' wall-clock time per time step: ', (wt1-wt0)/max(istep-istep0,1), ' s'
    write(*,'(a,es12.4,a)') ' wall-clock time per time step and grid point: ', &
         (wt1-wt0)/max(istep-istep0,1)/(real(nx,rp)*ny*nz), ' s'
    close(ilog)
    if (timing) close(itim)
  end if
  if (timing) call timer_report(istep-istep0, MPI_COMM_WORLD, trim(data_dir)//'/timing_report.txt')
  !
  !$acc exit data delete(u, v, w, p, ru, rv, rw, ruo, rvo, rwo, py, sc, rs, rso, lys, lysbc)
  call poisson_finalize()
  call grid_finalize()
  call decomp_finalize()
  call MPI_Finalize(ierr)
  !
contains
  !
  ! update_bcs for u, v, w and update_bcs_s for all scalars, with one z exchange for all fields
  ! (one NCCL group instead of 1 + nscal; same results)
  subroutine update_bcs_us()
    integer :: n
    call tic('bc:halo_xz'); call halo_xzn(u, v, w, sc, nscal); call toc('bc:halo_xz')
    call tic('bc:ghost_y')
    call bc_ghost_y(u, v, w, uwall_bot, uwall_top)
    do n = 1, nscal
      call bc_ghost_s(sc(:,:,:,n), sbc_bot(n), sbc_top(n), sval_bot(n), sval_top(n), yc)
    end do
    call toc('bc:ghost_y')
  end subroutine update_bcs_us
  !
  ! adaptive time step: dt grows by at most dt_growth, bounded by dt_max and the stability limits
  !   advection     cfl      >= |lambda dt| (imaginary axis; RK3 sqrt(3), 4 stages sqrt(8))
  !   diffusion     cfl_visc >= |lambda dt| (real axis; 2.51 / 2.79), wall-normal part only if theta < 1/2
  !   buoyancy      cfl      >= N dt, N^2 = sum |ri grad s|
  subroutine new_dt()
    real(rp) :: lim, lxz, rate, nb2
    call tic('dt')
    lim = huge(1._rp)
    rate = conv_rate(u, v, w, hc, dx, dz)
    if (rate > 0._rp) lim = cfl/(kconv*rate)
    lxz = (-l0 + 2*(l1 - l2 + l3))*(1/dx**2 + 1/dz**2)
    lim = min(lim, cfl_visc/(visc*(lxz + merge(lam_y_max, 0._rp, visc_theta < 0.5_rp))))
    nb2 = 0._rp
    do n = 1, nscal
      lim = min(lim, cfl_visc/(diff(n)*(lxz + merge(lam_s(n), 0._rp, scal_theta(n) < 0.5_rp))))
      if (ri(n) /= 0._rp) nb2 = nb2 + abs(ri(n))*grad_max(sc(:,:,:,n), hf, dx, dz)
    end do
    if (nb2 > 0._rp) lim = min(lim, cfl/sqrt(nb2))
    if (istep == istep0 + 1) then
      dtc = min(dtc, dt_max, lim)            ! first step: dt from the input (or the restart file)
    else
      dtc = min(dtc*dt_growth, dt_max, lim)
    end if
    call toc('dt')
  end subroutine new_dt
  !
  subroutine rk_update(g, z)
    real(rp), intent(in) :: g, z
    integer :: i, j, k, nxl_, nzl_, ny_
    real(rp) :: gdt, zdt
    nxl_ = nxl; nzl_ = nzl; ny_ = ny
    gdt = g*dtc; zdt = z*dtc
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
  subroutine rk_update_s(m, g, z)
    integer,  intent(in) :: m
    real(rp), intent(in) :: g, z
    integer :: i, j, k, nxl_, nzl_, ny_
    real(rp) :: gdt, zdt
    nxl_ = nxl; nzl_ = nzl; ny_ = ny
    gdt = g*dtc; zdt = z*dtc
    !$acc parallel loop collapse(3) default(present)
    do k = 1, nzl_
      do j = 1, ny_
        do i = 1, nxl_
          sc(i,j,k,m) = sc(i,j,k,m) + gdt*rs(i,j,k,m) + zdt*rso(i,j,k,m)
          rso(i,j,k,m) = rs(i,j,k,m)
        end do
      end do
    end do
  end subroutine rk_update_s
  !
  ! solve Lap(phi) = div(u*)/fac, u = u* - fac*grad(phi); p <- phi
  subroutine project(fac, cfr)
    real(rp), intent(in) :: fac
    logical, intent(in), optional :: cfr
    integer :: i, j, k, nxl_, nzl_, ny_
    real(rp) :: du, usum
    logical :: docfr
    nxl_ = nxl; nzl_ = nzl; ny_ = ny
    docfr = .false.; usum = 0._rp
    if (present(cfr)) docfr = cfr
    call tic('proj:divergence')
    if (docfr) then
      call divergence(u, v, w, dvt, dx, dz, 1._rp/fac, py, hc, usum)   ! + local sum of u*hc
    else
      call divergence(u, v, w, dvt, dx, dz, 1._rp/fac, py)
    end if
    call toc('proj:divergence')
    call poisson_solve(py)
    du = cfr_shift(fac, docfr, usum)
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
    call correct_vel(u, v, w, p, gpt, dx, dz, fac, du)
    call toc('proj:correct')
  end subroutine project
  !
  ! incremental version: phi = p(new) - p(old), u = u* - fac*grad(phi), p = p + phi
  ! (ru, no longer needed after the y-solves, holds phi with halos)
  subroutine project_incremental(fac, cfr)
    real(rp), intent(in) :: fac
    logical, intent(in), optional :: cfr
    integer :: i, j, k, nxl_, nzl_, ny_
    real(rp) :: du, usum
    logical :: docfr
    nxl_ = nxl; nzl_ = nzl; ny_ = ny
    docfr = .false.; usum = 0._rp
    if (present(cfr)) docfr = cfr
    call tic('proj:divergence')
    if (docfr) then
      call proj_divergence(u, v, w, dvt, dx, dz, 1._rp/fac, py, hc, usum)   ! + local sum of u*hc
    else
      call proj_divergence(u, v, w, dvt, dx, dz, 1._rp/fac, py)
    end if
    call toc('proj:divergence')
    call poisson_solve(py)
    du = cfr_shift(fac, docfr, usum)
    call tic('proj:correct')
    call proj_correct(u, v, w, p, ru, py, gpt, dx, dz, fac, du)   ! ru holds phi with halos
    call toc('proj:correct')
  end subroutine project_incremental
  !
  ! constant flow rate: shift du = ubulk - ub of u, added in the velocity correction (one pass over u
  ! less). ub is the bulk velocity of u* before the correction: the correction does not change it (the
  ! x-gradient of the periodic phi has zero mean), up to round-off. usum is the local sum of u*hc,
  ! computed in the divergence kernel. Also sets dpdx_app.
  real(rp) function cfr_shift(fac, cfr, usum) result(du)
    real(rp), intent(in) :: fac, usum
    logical, intent(in) :: cfr
    du = 0._rp
    if (.not. cfr) return
    call tic('cfr_forcing')
    ub = bulk_from_sum(usum, hc)
    du = ubulk - ub
    dpdx_app = (ubulk - ub)/fac
    call toc('cfr_forcing')
  end function cfr_shift
  !
  ! wall-normal gradient of a mean profile (cell centres) at both walls from the wall values
  subroutine wall_grad(pr, vb, vt, db, dt_)
    real(rp), intent(in)  :: pr(ny), vb, vt
    real(rp), intent(out) :: db, dt_
    integer :: m
    db  = gw_bot(0)*vb
    dt_ = gw_top(0)*vt
    do m = 1, nbmax
      db  = db  + gw_bot(m)*pr(m)
      dt_ = dt_ + gw_top(m)*pr(ny+1-m)
    end do
  end subroutine wall_grad
  !
  ! one line of log.dat (HiCHAN columns) and of stdout
  subroutine log_line()
    real(rp) :: sm(ny)
    call tic('diagnostics')
    call divergence(u, v, w, dvt, dx, dz, 1._rp, py)
    divm = max_divergence(py)
    ub = bulk_velocity(u, hc)
    call plane_profiles(u, v, w, prof)
    ekin = perturbation_energy(u, v, w, hc, hf, prof)
    call wall_grad(prof(:,1), uwall_bot, uwall_top, gb, gt)
    tauw = 0.5_rp*visc*(abs(gb) + abs(gt))
    retau = sqrt(tauw)/visc
    em = 0._rp
    if (mode_log_kx >= 0) em = mode_energy(u, v, w, hc, hf, dx, dz, mode_log_kx, mode_log_kz)
    do n = 1, nscal
      call mean_profile(sc(:,:,:,n), sm)
      call wall_grad(sm, sval_bot(n), sval_top(n), sgb(n), sgt(n))
      if (sbc_bot(n) == 'N') sgb(n) = sval_bot(n)
      if (sbc_top(n) == 'N') sgt(n) = sval_top(n)
    end do
    if (myid == 0) then
      write(ilog,'(i9,6es14.6,es11.3,2es14.6)', advance='no') istep, time, dtc, ub, dpdx_app, tauw, retau, &
                                                             divm, ekin, em
      do n = 1, nscal
        write(ilog,'(2es14.6)', advance='no') sgb(n), sgt(n)
      end do
      write(ilog,*)
      flush(ilog)
      write(*,'(a,i9,a,es12.5,a,es10.3,a,es12.5,a,es10.3,a,f9.3)') ' step ', istep, '  t = ', time, &
           '  dt = ', dtc, '  dpdx = ', dpdx_app, '  div = ', divm, '  Re_tau = ', retau
    end if
    if (divm /= divm .or. divm > 1.e3_rp) then
      if (myid == 0) write(*,'(a)') ' stag4dns: the simulation diverged (NaN or huge divergence)'
      call MPI_Abort(MPI_COMM_WORLD, 2, ierr)
    end if
    call toc('diagnostics')
  end subroutine log_line
  !
  ! wall-clock time of the step: max/min/mean over the ranks -> timing_steps.dat
  subroutine timing_step()
    real(rp) :: tl, tmx, tmn, tsm
    tl = MPI_Wtime() - tstep0
    call MPI_Reduce(tl, tmx, 1, MPI_DOUBLE_PRECISION, MPI_MAX, 0, MPI_COMM_WORLD, ierr)
    call MPI_Reduce(tl, tmn, 1, MPI_DOUBLE_PRECISION, MPI_MIN, 0, MPI_COMM_WORLD, ierr)
    call MPI_Reduce(tl, tsm, 1, MPI_DOUBLE_PRECISION, MPI_SUM, 0, MPI_COMM_WORLD, ierr)
    if (myid == 0) write(itim,'(i9,5es14.6)') istep, time, dtc, tmx, tmn, tsm/nproc
  end subroutine timing_step
  !
  logical function sample_due()
    integer(i8) :: k
    sample_due = .false.
    if (time < tsamples_start - 1.e-12_rp) return
    if (iout_samples > 0) sample_due = (mod(istep, iout_samples) == 0)
    if (tout_samples > 0._rp) then
      k = floor((time - tsamples_start)/tout_samples + 1.e-9_rp, i8)
      if (k > last_k) then
        last_k = k
        sample_due = .true.
      end if
    end if
  end function sample_due
  !
  subroutine write_sample()
    character(len=16) :: ct
    integer(i8) :: it
    it = nint(time*1.e4_rp, i8)
    write(ct,'(i6.6,a,i4.4)') it/10000, '.', mod(it, 10000_i8)
    call make_dir(samples_dir)
    call restart_write(trim(samples_dir)//'/restart_t'//trim(ct), time, istep, dtc, u, v, w, p, sc, nscal, &
                       lx, lz, grid_type, grid_alpha)
    call stats_state_write(trim(samples_dir)//'/restart_t'//trim(ct))
    if (myid == 0) write(*,'(a,a,a,es13.6,a)') ' sample ', trim(samples_dir)//'/restart_t'//trim(ct), &
                                               ' (t = ', time, ')'
  end subroutine write_sample
  !
  !=================================================================== initial conditions
  !
  ! deterministic, decomposition-independent pseudo-random number in [-0.5,0.5]
  pure function rnd(ig, j, kg, comp, seed) result(r)
    integer, intent(in) :: ig, j, kg, comp, seed
    real(rp) :: r, t
    t = sin(real(ig,rp)*12.9898_rp + real(j,rp)*78.233_rp + real(kg,rp)*37.719_rp + &
            real(comp,rp)*4.581_rp + real(seed,rp)*1.618_rp)*43758.5453_rp
    r = t - floor(t) - 0.5_rp
  end function rnd
  !
  ! random field (component comp) into a (1-ng..) array a: smooth in y and vanishing at the walls,
  ! spectrally filtered in x and z (filter_xz: kind, ax, az, n1)
  subroutine random_field(a, comp, seed, faces, kind, ax, az, n1)
    real(rp), intent(inout) :: a(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    integer, intent(in) :: comp, seed, kind, ax, az, n1
    logical, intent(in) :: faces
    real(rp) :: col(0:ny+1), yy
    integer :: i, j, k, it, jmax
    jmax = merge(ny-1, ny, faces)
    do k = 1, nzl
      do i = 1, nxl
        col = 0
        do j = 1, jmax
          col(j) = rnd(ioff+i, j, koff+k, comp, seed)
        end do
        do it = 1, 3                                    ! smoothing in y
          col(1:jmax) = 0.25_rp*(col(0:jmax-1) + 2*col(1:jmax) + col(2:jmax+1))
          col(0) = 0; col(jmax+1) = 0
        end do
        do j = 1, ny
          yy = merge(yf(j), yc(j), faces)
          py(i,j,k) = col(j)*(1._rp - yy**2)
        end do
        if (faces) py(i,ny,k) = 0._rp
      end do
    end do
    !$acc update device(py)
    call filter_xz(py, kind, ax, az, n1)
    !$acc update self(py)
    a = 0
    a(1:nxl, 1:ny, 1:nzl) = py
  end subroutine random_field
  !
  ! project (u,v,w) (host values) to divergence-free and scale the rms to rms_target
  ! (rms = sqrt(<u'u'+v'v'+w'w'>/3), as in HiCHAN)
  subroutine project_scale(rms_target)
    real(rp), intent(in) :: rms_target
    real(rp) :: e, fac
    !$acc update device(u, v, w)
    call update_bcs(u, v, w, 0._rp, 0._rp)
    call project(1._rp)
    call update_bcs(u, v, w, 0._rp, 0._rp)
    e = 2._rp*kinetic_energy(u, v, w, hc, hf)/3._rp
    fac = 0._rp
    if (e > 0._rp) fac = rms_target/sqrt(e)
    !$acc update self(u, v, w)
    u = fac*u; v = fac*v; w = fac*w
  end subroutine project_scale
  !
  subroutine init_velocity()
    real(rp) :: ulam, uref, y, x, z, kx, kz, wts(4)
    real(rp), allocatable :: lu(:,:,:), lv(:,:,:), lw(:,:,:)
    complex(rp), allocatable :: md(:,:)
    complex(rp) :: mu, mw, ph
    real(rp) :: ur, ui, vr, vi, wr, wi
    integer :: i, j, k, iu, ios, idx(4)
    ulam = 1.5_rp*ubulk
    if (forcing == 'cpg') ulam = 0.5_rp*dpdx*re
    if (trim(init_type) == 'zero' .or. trim(init_type) == 'zero_noise') ulam = 0._rp
    uref = (2._rp/3._rp)*abs(ulam)
    if (uref == 0._rp) uref = 1._rp
    u = 0; v = 0; w = 0
    select case (trim(init_type))
    case ('laminar', 'zero')
    case ('noise', 'zero_noise')
      call random_field(u, 1, init_seed, .false., 1, max(1,nx/6), max(1,nz/6), 1)
      call random_field(v, 2, init_seed, .true.,  1, max(1,nx/6), max(1,nz/6), 1)
      call random_field(w, 3, init_seed, .false., 1, max(1,nx/6), max(1,nz/6), 1)
      call project_scale(init_amp*uref)
    case ('largescale')
      ! large scales (wavelengths L/ls_nmax .. L/ls_nmin), rms init_amp*U_b, plus noise, rms init_noise*U_b
      allocate(lu, lv, lw, mold=u)
      call random_field(u, 1, init_seed, .false., 2, min(ls_nmax,nx/2-1), min(ls_nmax,nz/2-1), ls_nmin)
      call random_field(v, 2, init_seed, .true.,  2, min(ls_nmax,nx/2-1), min(ls_nmax,nz/2-1), ls_nmin)
      call random_field(w, 3, init_seed, .false., 2, min(ls_nmax,nx/2-1), min(ls_nmax,nz/2-1), ls_nmin)
      call project_scale(init_amp*uref)
      lu = u; lv = v; lw = w
      call random_field(u, 1, init_seed+1000, .false., 1, max(1,nx/3), max(1,nz/3), 1)
      call random_field(v, 2, init_seed+1000, .true.,  1, max(1,nx/3), max(1,nz/3), 1)
      call random_field(w, 3, init_seed+1000, .false., 1, max(1,nx/3), max(1,nz/3), 1)
      call project_scale(init_noise*uref)
      u = u + lu; v = v + lv; w = w + lw
      deallocate(lu, lv, lw)
    case ('mode')
      ! one Fourier mode from mode_file: ny lines Re(u) Im(u) Re(v) Im(v) Re(w) Im(w) at the grid
      ! points (HiCHAN format); u, w interpolated to the cell centres; field 2*init_amp*Re[..]
      allocate(md(0:ny,3))
      open(newunit=iu, file=trim(mode_file), status='old', action='read', iostat=ios)
      if (ios /= 0) call abort_run('cannot open mode file '//trim(mode_file))
      do j = 0, ny
        read(iu,*,iostat=ios) ur, ui, vr, vi, wr, wi
        if (ios /= 0) call abort_run('mode file too short')
        md(j,:) = [cmplx(ur,ui,rp), cmplx(vr,vi,rp), cmplx(wr,wi,rp)]
      end do
      close(iu)
      kx = 2*pi*mode_kx/lx; kz = 2*pi*mode_kz/lz
      do j = 1, ny
        call interp_weights(yc(j), ny+1, yf(0:ny), idx, wts)
        mu = sum(wts*md(idx-1,1)); mw = sum(wts*md(idx-1,3))
        do k = 1, nzl
          do i = 1, nxl
            x = (ioff+i)*dx; z = (koff+k-0.5_rp)*dz
            ph = cmplx(cos(kx*x+kz*z), sin(kx*x+kz*z), rp)
            u(i,j,k) = 2*init_amp*real(mu*ph, rp)
            x = (ioff+i-0.5_rp)*dx; z = (koff+k)*dz
            ph = cmplx(cos(kx*x+kz*z), sin(kx*x+kz*z), rp)
            w(i,j,k) = 2*init_amp*real(mw*ph, rp)
            if (j < ny) then
              x = (ioff+i-0.5_rp)*dx; z = (koff+k-0.5_rp)*dz
              ph = cmplx(cos(kx*x+kz*z), sin(kx*x+kz*z), rp)
              v(i,j,k) = 2*init_amp*real(md(j,2)*ph, rp)
            end if
          end do
        end do
      end do
      deallocate(md)
    case default
      call abort_run('unknown init_type '//trim(init_type))
    end select
    ! laminar (and Couette) base flow
    do j = 1, ny
      y = yc(j)
      u(1:nxl,j,1:nzl) = u(1:nxl,j,1:nzl) + ulam*(1._rp - y**2) + 0.5_rp*(uwall_bot*(1-y) + uwall_top*(1+y))
    end do
    v(:,0,:) = 0; v(:,ny,:) = 0
    !$acc update device(u, v, w)
  end subroutine init_velocity
  !
  subroutine init_scalar(m)
    integer, intent(in) :: m
    real(rp) :: y, x, z, kx, kz, wts(4), e, ur, ui, fac
    complex(rp), allocatable :: md(:)
    complex(rp) :: ms
    integer :: i, j, k, iu, ios, idx(4)
    sc(:,:,:,m) = 0
    select case (trim(sinit(m)))
    case ('linear', 'noise', 'mode', 'zero')
    case default
      call abort_run('unknown sinit '//trim(sinit(m)))
    end select
    if (trim(sinit(m)) == 'noise') then
      call random_field(sc(:,:,:,m), 3+m, init_seed, .false., 1, max(1,nx/6), max(1,nz/6), 1)
      e = 0._rp
      do j = 1, ny
        e = e + hc(j)*sum(sc(1:nxl,j,1:nzl,m)**2)
      end do
      call MPI_Allreduce(MPI_IN_PLACE, e, 1, MPI_DOUBLE_PRECISION, MPI_SUM, comm_cart, ierr)
      e = e/(2._rp*real(nx,rp)*real(nz,rp))
      fac = 0._rp; if (e > 0._rp) fac = init_amp/sqrt(e)
      sc(:,:,:,m) = fac*sc(:,:,:,m)
    end if
    if (trim(sinit(m)) == 'mode') then
      ! stag4dns extension: ny lines Re(s) Im(s) at the grid points, field 2*init_amp*Re[..]
      allocate(md(0:ny))
      open(newunit=iu, file=trim(smode_file), status='old', action='read', iostat=ios)
      if (ios /= 0) call abort_run('cannot open scalar mode file '//trim(smode_file))
      do j = 0, ny
        read(iu,*,iostat=ios) ur, ui
        if (ios /= 0) call abort_run('scalar mode file too short')
        md(j) = cmplx(ur, ui, rp)
      end do
      close(iu)
      kx = 2*pi*mode_kx/lx; kz = 2*pi*mode_kz/lz
      do j = 1, ny
        call interp_weights(yc(j), ny+1, yf(0:ny), idx, wts)
        ms = sum(wts*md(idx-1))
        do k = 1, nzl
          do i = 1, nxl
            x = (ioff+i-0.5_rp)*dx; z = (koff+k-0.5_rp)*dz
            sc(i,j,k,m) = 2*init_amp*real(ms*cmplx(cos(kx*x+kz*z), sin(kx*x+kz*z), rp), rp)
          end do
        end do
      end do
      deallocate(md)
    end if
    if (trim(sinit(m)) /= 'zero' .and. sbc_bot(m) == 'D' .and. sbc_top(m) == 'D') then
      do j = 1, ny
        y = yc(j)
        sc(1:nxl,j,1:nzl,m) = sc(1:nxl,j,1:nzl,m) + 0.5_rp*(sval_bot(m)*(1-y) + sval_top(m)*(1+y))
      end do
    end if
    !$acc update device(sc(:,:,:,m))
  end subroutine init_scalar
end program stag4dns
