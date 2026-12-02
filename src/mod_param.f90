!-----------------------------------------------------------------------
! stag4dns -- run-time parameters (namelist &dns in input.nml)
!-----------------------------------------------------------------------
module mod_param
  use mod_types
  implicit none
  ! grid / domain (x streamwise, y wall-normal, z spanwise)
  integer  :: nx = 64, ny = 64, nz = 64
  real(rp) :: lx = 4*pi, ly = 2._rp, lz = 2*pi     ! ly = wall-to-wall distance
  real(rp) :: gamma_y = 1.8_rp                      ! tanh clustering at both walls (0 = uniform)
  ! physics
  real(rp) :: visc = 1._rp/2800._rp                 ! kinematic viscosity
  character(len=8) :: forcing = 'cfr'               ! 'cfr' (const. flow rate) | 'cpg' (const. pressure gradient) | 'none'
  real(rp) :: ubulk  = 1._rp                        ! target bulk velocity for 'cfr'
  real(rp) :: bforce = 0._rp                        ! body force = -dP/dx for 'cpg'
  real(rp) :: uwall_bot = 0._rp, uwall_top = 0._rp  ! wall velocities (Couette)
  ! time integration
  real(rp) :: cfl = 1.0_rp                          ! dt*max(|u|/dx+|v|/dy+|w|/dz); RK3 limit ~1.48
  real(rp) :: dt_fixed = -1._rp                     ! >0: use a fixed time step
  logical  :: implicit_y = .true.                   ! Crank-Nicolson wall-normal diffusion (else explicit)
  integer  :: nsteps = 1000
  real(rp) :: tend = huge(1._rp)
  ! output
  integer  :: nlog = 10, nstat = 10, nrestart = 1000
  real(rp) :: tstat_start = 0._rp                   ! start averaging statistics at this time
  ! initial condition / restart
  logical  :: restart = .false.
  character(len=16) :: init_type = 'poiseuille'     ! 'poiseuille' | 'couette' | 'zero' | 'tswave'
  real(rp) :: noise = 0.1_rp                        ! random-perturbation amplitude (relative)
  real(rp) :: ts_amp = 1.e-4_rp                     ! TS-wave amplitude (init_type='tswave', needs tswave.dat)
  logical  :: timers = .true.                       ! wall-clock timers (report in timers.out)
  ! passive scalar theta: d(theta)/dt + u.grad(theta) = kappa Lap(theta) + sc_source
  logical  :: scalar = .false.
  real(rp) :: kappa = 1._rp/2800._rp                ! diffusivity (= visc/Pr)
  real(rp) :: sc_bot = 0._rp, sc_top = 1._rp        ! Dirichlet wall values
  real(rp) :: sc_source = 0._rp                     ! uniform volumetric source Q
  character(len=16) :: sc_init = 'linear'           ! 'linear' | 'zero' | 'mode' (needs scmode.dat)
  real(rp) :: sc_noise = 0._rp                      ! random perturbation amplitude
  real(rp) :: sc_amp = 1.e-2_rp                     ! amplitude of the 'mode' initial condition
  ! domain decomposition (0 = automatic)
  integer  :: p1 = 0, p2 = 0
  !
  namelist /dns/ nx, ny, nz, lx, ly, lz, gamma_y, visc, forcing, ubulk, bforce, &
                 uwall_bot, uwall_top, cfl, dt_fixed, implicit_y, nsteps, tend, nlog, nstat, &
                 nrestart, tstat_start, restart, init_type, noise, ts_amp, timers, p1, p2, &
                 scalar, kappa, sc_bot, sc_top, sc_source, sc_init, sc_noise, sc_amp
contains
  subroutine read_input(fname)
    character(len=*), intent(in) :: fname
    integer :: iu, ios
    open(newunit=iu, file=fname, status='old', action='read', iostat=ios)
    if (ios /= 0) then
      write(*,*) 'ERROR: cannot open ', trim(fname)
      error stop 1
    end if
    read(iu, nml=dns, iostat=ios)
    if (ios /= 0) then
      write(*,*) 'ERROR: problem reading namelist &dns in ', trim(fname)
      error stop 1
    end if
    close(iu)
  end subroutine read_input
end module mod_param
