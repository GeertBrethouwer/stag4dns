!-----------------------------------------------------------------------
! stag4dns -- input parameters (input.nml) in the format of HiCHAN
! (github.com/GeertBrethouwer/hichan): namelists &grid &physics &time
! &init &output &scalars &buoyancy &parallel, same item names, defaults
! and units:
!   lengths in channel half-heights h (walls at y = -1 and y = +1),
!   velocities in U_ref (the bulk velocity for forcing = 'cfr'),
!   Re = U_ref h / nu, Pr(n) = nu / kappa(n) (Prandtl or Schmidt number).
! Differences to HiCHAN:
!   * nx, nz are numbers of GRID POINTS (finite differences), not Fourier
!     modes; ny is, as in HiCHAN, the number of points in y including the
!     walls (= cell faces of the staggered grid; ny-1 cells)
!   * items that only make sense for HiCHAN's spectral/compact method are
!     read and ignored (fd_order, dealias, fft_2d, ns_method, vv_neumann,
!     nl_form, impl_maxit, impl_tol, pres_lu_stored, scal_form,
!     transpose_prec, cudecomp_*): a note is printed when they differ from the HiCHAN defaults
!   * transpose_lib: 'auto' (NCCL in the GPU build, else MPI), 'nccl' or 'mpi'; HiCHAN's
!     'cudecomp'/'diezdecomp' mean 'auto' here
!   * extensions: uwall_bot, uwall_top (&physics, Couette flow);
!     sinit(n) = 'mode' with smode_file (&scalars); zmarch, kchunk (&parallel, loop order of the rhs kernels)
!-----------------------------------------------------------------------
module mod_param
  use mpi
  use mod_types
  implicit none
  public
  integer, parameter :: nscal_max = 16
  ! &grid
  integer  :: nx = 64, ny = 65, nz = 64     ! grid points in x, z; points in y incl. the walls
  real(rp) :: lx = 2*pi, lz = pi            ! box size (half-height h = 1, y in [-1,1])
  character(len=16)  :: grid_type = 'tanh'  ! 'tanh', 'uniform' or 'file'
  real(rp) :: grid_alpha = 2._rp            ! tanh stretching: y = tanh(alpha(xi-1/2))/tanh(alpha/2)
  character(len=256) :: grid_file = 'grid.in'
  integer  :: fd_order = 6                  ! (HiCHAN only)
  logical  :: dealias = .true.              ! (HiCHAN only)
  logical  :: fft_2d = .false.              ! (HiCHAN only)
  ! &physics
  real(rp) :: re = 2800._rp                 ! Reynolds number U_ref h / nu
  character(len=3) :: forcing = 'cfr'       ! 'cfr' or 'cpg'
  real(rp) :: ubulk = 1._rp                 ! bulk velocity for 'cfr'
  real(rp) :: dpdx  = 0._rp                 ! -dp/dx for 'cpg'
  real(rp) :: visc_theta = 0._rp            ! wall-normal viscous term: 0 explicit, >0 theta-method (0.5 CN)
  character(len=3)  :: ns_method = 'im'     ! (HiCHAN only)
  character(len=8)  :: vv_neumann = 'explicit'
  character(len=16) :: nl_form = 'rotational'
  integer  :: impl_maxit = 10
  real(rp) :: impl_tol = 1.e-12_rp
  logical  :: pres_lu_stored = .true.
  real(rp) :: uwall_bot = 0._rp, uwall_top = 0._rp   ! stag4dns extension: wall velocities (Couette)
  ! &time
  integer  :: nstep = 1000
  real(rp) :: tmax  = huge(1._rp)
  real(rp) :: wall_time_max = huge(1._rp)
  real(rp) :: dt    = 1.e-5_rp              ! fixed time step, or the first step of an adaptive run
  logical  :: fixed_dt = .false.
  real(rp) :: dt_max = 1._rp
  real(rp) :: dt_growth = 1.1_rp
  real(rp) :: cfl = 1.0_rp                  ! |lambda dt| on the imaginary axis (RK3: sqrt(3), 4 stages: sqrt(8))
  real(rp) :: cfl_visc = 1.5_rp             ! |lambda dt| on the real axis for explicit diffusion (2.51 / 2.79)
  integer  :: rk_stages = 3
  ! &init
  character(len=16) :: init_type = 'laminar' ! 'laminar','noise','largescale','zero','zero_noise','mode','restart'
  real(rp) :: init_amp = 0.1_rp
  real(rp) :: init_noise = 0.01_rp
  integer  :: ls_nmin = 10, ls_nmax = 40
  integer  :: init_seed = 1
  character(len=256) :: mode_file = 'mode.in'
  integer  :: mode_kx = 1, mode_kz = 0
  character(len=256) :: restart_file = 'restart'
  logical  :: reset_time = .false.
  ! &output
  character(len=256) :: data_dir = 'data'
  integer  :: iout_log = 10, iout_stats = 10, iout_save_stats = 1000, iout_restart = 5000, iout_field = 0
  real(rp) :: tstats_start = 0._rp
  logical  :: stats_restart = .true.
  integer  :: iout_samples = 0
  real(rp) :: tout_samples = 0._rp, tsamples_start = 0._rp
  character(len=256) :: samples_dir = ''
  integer  :: mode_log_kx = -1, mode_log_kz = 0
  logical  :: timing = .false., timing_sync = .true.
  ! &scalars
  integer  :: nscal = 0
  real(rp) :: pr(nscal_max) = 1._rp
  real(rp) :: scal_theta(nscal_max) = 0.5_rp
  character(len=1) :: sbc_bot(nscal_max) = 'D', sbc_top(nscal_max) = 'D'
  real(rp) :: sval_bot(nscal_max) = 1._rp, sval_top(nscal_max) = -1._rp
  real(rp) :: ssrc_const(nscal_max) = 0._rp
  real(rp) :: ssrc_u(nscal_max) = 0._rp
  character(len=16) :: sinit(nscal_max) = 'linear'
  character(len=12) :: scal_form = 'advective'      ! (HiCHAN only; stag4dns: conservative divergence form)
  character(len=256) :: smode_file = 'smode.in'     ! stag4dns extension: sinit = 'mode'
  ! &buoyancy
  real(rp) :: gravity(3) = [0._rp, -1._rp, 0._rp]
  real(rp) :: ri(nscal_max) = 0._rp
  ! &parallel
  integer :: pdims(2) = [0, 0]
  character(len=12) :: transpose_lib = 'auto'      ! 'auto' (NCCL in the GPU build, else MPI), 'nccl' or 'mpi'
  character(len=8)  :: transpose_prec = 'double'
  integer :: cudecomp_t_backend = 0
  ! stag4dns extension: loop order of the momentum and scalar right-hand-side kernels on the GPU:
  ! .true. = each thread steps through z (parallel over x and y), .false. = one thread per point;
  ! kchunk > 1: each thread steps through kchunk consecutive z points (overrides zmarch)
  ! (profile of 5 Dec 2026, momentum kernels on GH200: kchunk = 16 without register limit 44.6 ms,
  !  zmarch = .false. with 128 registers 48.2 ms, zmarch = .true. 54.1 ms)
  logical :: zmarch = .false.
  integer :: kchunk = 16
  ! stag4dns extension: momentum kernels split into the convective part and the rest (two kernels
  ! per component, fewer registers each; same results)
  logical :: mom_split = .false.
  ! stag4dns extension (test): the momentum equations (whole right-hand sides) by CUDA Fortran kernels
  ! with shared-memory tiling (mod_cuf.F90; only in a GPU build with make ... CUF=1)
  logical :: mom_cuf = .false.
  ! equations done by the CUDA Fortran kernels with mom_cuf (any of the letters u, v, w)
  character(len=3) :: mom_cuf_eqs = 'uvw'
  ! mom_cuf_u2 (test): the u-equation by mom_u2_kernel (two adjacent y-rows per thread) instead of
  ! mom_u_kernel (same results)
  logical :: mom_cuf_u2 = .false.
  ! stag4dns extension (test): the scalar right-hand side (scalar_rhs) by a CUDA Fortran kernel
  ! (mod_cuf.F90; only with CUF=1)
  logical :: scal_cuf = .false.
  ! stag4dns extension: the divergence and the velocity correction of the incremental projection by
  ! CUDA Fortran kernels (mod_cuf.F90; only with CUF=1)
  logical :: proj_cuf = .false.
  ! proj_cuf_ty: tile height of the projection kernels, 16 (blocks of 32 x 16, one per SM) or 8 (32 x 8,
  ! two per SM; default: profile of 12 Dec 2026, divergence 3.8 against 4.1 ms, correction 7.7 against 7.8 ms);
  ! proj_cuf_div = .false.: the divergence by OpenACC, only the correction by CUDA
  integer :: proj_cuf_ty = 8
  logical :: proj_cuf_div = .true.
  ! stag4dns extension: the slab transposes of the Poisson solver (NCCL) are done in tr_chunks pieces
  ! (ranges of y), so that the packing of one piece overlaps the communication of the previous one
  ! (1 = in one piece, without overlap)
  integer :: tr_chunks = 4
  logical :: cudecomp_enable_nccl = .true., cudecomp_enable_nvshmem = .false.
  !
  ! derived quantities
  real(rp) :: visc, diff(nscal_max)
  real(rp) :: gvec(3) = 0._rp
  logical  :: is_buoyant = .false.
  real(rp), parameter :: rk3_gam(3) = [ 8._rp/15._rp, 5._rp/12._rp,  3._rp/4._rp]
  real(rp), parameter :: rk3_zet(3) = [ 0._rp      ,-17._rp/60._rp,-5._rp/12._rp]
  real(rp), parameter :: rk4_gam(4) = [ 8._rp/17._rp, 17._rp/60._rp, 5._rp/12._rp, 3._rp/4._rp]
  real(rp), parameter :: rk4_zet(4) = [ 0._rp      ,-15._rp/68._rp,-17._rp/60._rp,-5._rp/12._rp]
  real(rp) :: rk_gam(4) = 0._rp, rk_zet(4) = 0._rp
contains
  !
  subroutine abort_input(msg)
    character(len=*), intent(in) :: msg
    integer :: ierr
    write(*,'(a)') 'stag4dns ERROR: '//trim(msg)
    flush(6)
    call MPI_Abort(MPI_COMM_WORLD, 1, ierr)
    stop 1
  end subroutine abort_input
  !
  subroutine read_input(myid)
    integer, intent(in) :: myid
    integer :: iu, ios
    namelist /grid/ nx, ny, nz, lx, lz, grid_type, grid_alpha, grid_file, fd_order, dealias, fft_2d
    namelist /physics/ re, forcing, ubulk, dpdx, ns_method, vv_neumann, nl_form, visc_theta, impl_maxit, &
                       impl_tol, pres_lu_stored, uwall_bot, uwall_top
    namelist /time/ nstep, tmax, wall_time_max, dt, fixed_dt, dt_max, dt_growth, cfl, cfl_visc, rk_stages
    namelist /init/ init_type, init_amp, init_noise, ls_nmin, ls_nmax, init_seed, mode_file, mode_kx, mode_kz, &
                    restart_file, reset_time
    namelist /output/ data_dir, iout_log, iout_stats, iout_save_stats, iout_restart, iout_field, tstats_start, &
                      stats_restart, iout_samples, tout_samples, tsamples_start, samples_dir, &
                      mode_log_kx, mode_log_kz, timing, timing_sync
    namelist /scalars/ nscal, pr, scal_theta, sbc_bot, sbc_top, sval_bot, sval_top, ssrc_const, ssrc_u, sinit, &
                       scal_form, smode_file
    namelist /buoyancy/ gravity, ri
    namelist /parallel/ pdims, transpose_lib, transpose_prec, cudecomp_t_backend, cudecomp_enable_nccl, &
                        cudecomp_enable_nvshmem, fft_2d, zmarch, kchunk, tr_chunks, mom_split, mom_cuf, &
                        mom_cuf_eqs, scal_cuf, proj_cuf, &
                        proj_cuf_ty, proj_cuf_div, mom_cuf_u2
    open(newunit=iu, file='input.nml', status='old', action='read', iostat=ios)
    if (ios /= 0) call abort_input('cannot open input.nml')
    read(iu, nml=grid,     iostat=ios); if (ios /= 0) call abort_input('error reading namelist &grid')
    rewind(iu)
    read(iu, nml=physics,  iostat=ios); if (ios /= 0) call abort_input('error reading namelist &physics')
    rewind(iu)
    read(iu, nml=time,     iostat=ios); if (ios /= 0) call abort_input('error reading namelist &time')
    rewind(iu)
    read(iu, nml=init,     iostat=ios); if (ios /= 0) call abort_input('error reading namelist &init')
    rewind(iu)
    read(iu, nml=output,   iostat=ios); if (ios /= 0) call abort_input('error reading namelist &output')
    rewind(iu)
    read(iu, nml=scalars,  iostat=ios); if (ios > 0)  call abort_input('error reading namelist &scalars')
    rewind(iu)
    read(iu, nml=buoyancy, iostat=ios); if (ios > 0)  call abort_input('error reading namelist &buoyancy')
    rewind(iu)
    read(iu, nml=parallel, iostat=ios); if (ios > 0)  call abort_input('error reading namelist &parallel')
    close(iu)
    !
    if (mod(nx,2) /= 0 .or. mod(nz,2) /= 0) call abort_input('nx and nz must be even')
    if (ny < 9) call abort_input('ny must be at least 9')
    if (dt <= 0._rp) call abort_input('dt must be > 0')
    if (all(rk_stages /= [3,4])) call abort_input('rk_stages must be 3 or 4')
    if (dt_growth < 1._rp) call abort_input('dt_growth must be >= 1')
    if (visc_theta < 0._rp .or. visc_theta > 1._rp) call abort_input('0 <= visc_theta <= 1 required')
    if (any(scal_theta(:) < 0._rp .or. scal_theta(:) > 1._rp)) call abort_input('0 <= scal_theta <= 1 required')
    if (nscal < 0 .or. nscal > nscal_max) call abort_input('0 <= nscal <= 16 required')
    if (all(forcing /= ['cfr','cpg'])) call abort_input('forcing must be cfr or cpg')
    if (any(sbc_bot(1:max(nscal,1)) /= 'D' .and. sbc_bot(1:max(nscal,1)) /= 'N') .or. &
        any(sbc_top(1:max(nscal,1)) /= 'D' .and. sbc_top(1:max(nscal,1)) /= 'N')) &
      call abort_input("sbc_bot and sbc_top must be 'D' or 'N'")
    if (ls_nmin < 1 .or. ls_nmax < ls_nmin) call abort_input('&init: 1 <= ls_nmin <= ls_nmax required')
    if (len_trim(samples_dir) == 0) samples_dir = trim(data_dir)//'/samples'
#ifndef _CUF
    if (mom_cuf) then
      if (myid == 0) write(*,'(a)') 'NOTE: mom_cuf = .true. needs a GPU build with CUF=1 (make ... CUF=1); ignored'
      mom_cuf = .false.
    end if
    if (scal_cuf) then
      if (myid == 0) write(*,'(a)') 'NOTE: scal_cuf = .true. needs a GPU build with CUF=1 (make ... CUF=1); ignored'
      scal_cuf = .false.
    end if
    if (proj_cuf) then
      if (myid == 0) write(*,'(a)') 'NOTE: proj_cuf = .true. needs a GPU build with CUF=1 (make ... CUF=1); ignored'
      proj_cuf = .false.
    end if
#endif
    if (proj_cuf_ty /= 16 .and. proj_cuf_ty /= 8) call abort_input('proj_cuf_ty must be 16 or 8')
    if (rk_stages == 4) then
      rk_gam = rk4_gam; rk_zet = rk4_zet
    else
      rk_gam(1:3) = rk3_gam; rk_zet(1:3) = rk3_zet
    end if
    visc = 1._rp/re
    diff(:) = visc/pr(:)
    is_buoyant = any(ri(1:nscal) /= 0._rp)
    if (is_buoyant) then
      if (norm2(gravity) == 0._rp) call abort_input('&buoyancy: gravity must be a non-zero vector')
      gvec(:) = gravity(:)/norm2(gravity)
    end if
    if (myid == 0) call print_setup()
  end subroutine read_input
  !
  subroutine print_setup()
    integer :: n
    character(len=*), parameter :: f1 = '(1x,a,t38,a)', fi = '(1x,a,t38,3(i0,:,1x))', fr = '(1x,a,t38,4(es12.5,:,1x))'
    write(*,'(a)') ' =============================== stag4dns run set-up ==============================='
    write(*,fi) 'grid points nx, ny (with walls), nz', nx, ny, nz
    write(*,fr) 'box lx, lz (half-height h = 1)', lx, lz
    write(*,f1) 'wall-normal grid', trim(grid_type)
    if (trim(grid_type) == 'tanh') write(*,fr) '  stretching alpha_s', grid_alpha
    write(*,f1) 'discretisation', '4th-order staggered FD, kinetic-energy preserving'
    write(*,fr) 'Reynolds number re', re
    if (forcing == 'cfr') then
      write(*,fr) 'constant flow rate, ubulk', ubulk
    else
      write(*,fr) 'constant pressure gradient -dp/dx', dpdx
    end if
    if (uwall_bot /= 0._rp .or. uwall_top /= 0._rp) write(*,fr) 'wall velocities (bottom, top)', uwall_bot, uwall_top
    if (visc_theta > 0._rp) then
      write(*,fr) 'wall-normal viscous term, theta', visc_theta
    else
      write(*,f1) 'viscous term', 'explicit (RK3)'
    end if
    if (fixed_dt) then
      write(*,fr) 'fixed time step dt', dt
    else
      write(*,fr) 'adaptive time step, cfl, cfl_visc', cfl, cfl_visc
    end if
    write(*,fi) 'low-storage RK3, stages', rk_stages
    write(*,fi) 'nstep (steps of this run)', nstep
    if (tmax < huge(1._rp)) write(*,fr) 'tmax', tmax
    write(*,f1) 'initial condition', trim(init_type)
    write(*,fi) 'number of scalars', nscal
    do n = 1, nscal
      write(*,'(1x,a,i0,a,es10.3,a,f5.2,a,a1,a,es10.3,a,a1,a,es10.3,a,es10.3)') &
        '  scalar ', n, ': Pr = ', pr(n), ', theta = ', scal_theta(n), ', bottom ', sbc_bot(n), ' = ', sval_bot(n), &
        ', top ', sbc_top(n), ' = ', sval_top(n), ', Ri = ', ri(n)
    end do
    if (is_buoyant) write(*,fr) 'gravity direction (unit vector)', gvec
    write(*,f1) 'output directory', trim(data_dir)
    if (tr_chunks > 1) &
      write(*,'(a,i0,a)') '  slab transposes (NCCL): ', tr_chunks, ' pieces, packing overlapped with NCCL (tr_chunks)'
    if (kchunk > 1) then
      write(*,'(a,i0,a)') '  rhs kernels: runs of ', kchunk, ' z points per thread (kchunk)'
    else if (zmarch) then
      write(*,'(a)') '  rhs kernels: each thread steps through z (zmarch = .true.)'
    end if
    if (mom_split) write(*,'(a)') '  momentum kernels: convective part and rest in separate kernels (mom_split)'
    if (mom_cuf) write(*,'(3a)') '  momentum equations ', trim(mom_cuf_eqs), ': CUDA Fortran kernels of mod_cuf (mom_cuf)'
    if (mom_cuf .and. mom_cuf_u2 .and. index(mom_cuf_eqs, 'u') > 0) &
      write(*,'(a)') '  u-equation: two y-rows per thread (mom_u2_kernel, mom_cuf_u2)'
    if (scal_cuf) write(*,'(a)') '  scalar right-hand side: CUDA Fortran kernel of mod_cuf (scal_cuf)'
    if (proj_cuf) then
      if (proj_cuf_div) then
        write(*,'(a,i0,a)') '  projection (divergence, velocity correction): CUDA Fortran kernels of mod_cuf ' // &
          '(proj_cuf), tiles 32 x ', proj_cuf_ty, ' (proj_cuf_ty)'
      else
        write(*,'(a,i0,a)') '  projection (velocity correction only, proj_cuf_div = F): CUDA Fortran kernel ' // &
          'of mod_cuf (proj_cuf), tiles 32 x ', proj_cuf_ty, ' (proj_cuf_ty)'
      end if
    end if
    ! HiCHAN items without effect here
    if (fd_order /= 6 .or. .not. dealias .or. fft_2d) &
      write(*,'(a)') '  note: fd_order, dealias, fft_2d are HiCHAN settings and are ignored (4th-order FD)'
    if (ns_method /= 'im' .or. trim(nl_form) /= 'rotational' .or. trim(vv_neumann) /= 'explicit') &
      write(*,'(a)') '  note: ns_method, nl_form, vv_neumann are HiCHAN settings and are ignored'
    if (nscal > 0 .and. trim(scal_form) /= 'advective') &
      write(*,'(a)') '  note: scal_form is ignored (stag4dns: divergence form that conserves the scalar variance)'
    if (trim(transpose_lib) == 'cudecomp' .or. trim(transpose_lib) == 'diezdecomp') &
      write(*,'(a)') "  note: transpose_lib = '"//trim(transpose_lib)//"' is a HiCHAN library; stag4dns uses 'auto'"
    if (trim(transpose_prec) /= 'double') &
      write(*,'(a)') '  note: transpose_prec is ignored (stag4dns: double precision)'
    if (iout_field > 0) write(*,'(a)') '  note: iout_field (3D field output) is not implemented; ignored'
    write(*,'(a)') ' ===================================================================================='
  end subroutine print_setup
end module mod_param
