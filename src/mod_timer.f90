!-----------------------------------------------------------------------
! stag4dns -- simple named wall-clock timers
!   call tic('name') / call toc('name')   (nesting allowed)
!   call timer_report(nsteps, comm, file) (collective; prints table, writes file)
! An "!$acc wait" before reading the clock makes GPU timings meaningful
! (all kernels and cuFFT run on the synchronous default queue).
! The overhead is a few microseconds per call; set timers_on = .false.
! to disable.
!-----------------------------------------------------------------------
module mod_timer
  use mpi
  use mod_types
  implicit none
  private
  public :: tic, toc, timer_report, timer_reset, timers_on, timers_sync
  integer, parameter :: ntmax = 40
  logical :: timers_on = .true.
  logical :: timers_sync = .true.   ! wait for the GPU before reading the clock
  integer :: nt = 0
  character(len=24) :: tname(ntmax)
  real(rp) :: ttot(ntmax) = 0, tstart(ntmax) = 0
  integer  :: ncall(ntmax) = 0
contains
  integer function tindex(name)
    character(len=*), intent(in) :: name
    integer :: n
    do n = 1, nt
      if (tname(n) == name) then
        tindex = n; return
      end if
    end do
    if (nt == ntmax) then
      tindex = 0; return
    end if
    nt = nt + 1; tname(nt) = name; tindex = nt
  end function tindex
  !
  ! forget the times so far (start-up), keep the names
  subroutine timer_reset()
    ttot = 0; ncall = 0
  end subroutine timer_reset
  !
  subroutine tic(name)
    character(len=*), intent(in) :: name
    integer :: n
    if (.not. timers_on) return
    n = tindex(name); if (n == 0) return
    if (timers_sync) then
      !$acc wait
    end if
    tstart(n) = MPI_Wtime()
  end subroutine tic
  !
  subroutine toc(name)
    character(len=*), intent(in) :: name
    integer :: n
    if (.not. timers_on) return
    n = tindex(name); if (n == 0) return
    if (timers_sync) then
      !$acc wait
    end if
    ttot(n) = ttot(n) + (MPI_Wtime() - tstart(n))
    ncall(n) = ncall(n) + 1
  end subroutine toc
  !
  ! min / avg / max over ranks; percentages relative to the timer 'step'
  subroutine timer_report(nsteps, comm, fname)
    integer, intent(in) :: nsteps, comm
    character(len=*), intent(in) :: fname
    real(rp) :: tmin(ntmax), tmax(ntmax), tavg(ntmax), tref
    integer :: n, ierr, myid, nproc, iu, nref
    call MPI_Comm_rank(comm, myid, ierr)
    call MPI_Comm_size(comm, nproc, ierr)
    if (nt == 0) return
    call MPI_Allreduce(ttot, tmin, nt, MPI_DOUBLE_PRECISION, MPI_MIN, comm, ierr)
    call MPI_Allreduce(ttot, tmax, nt, MPI_DOUBLE_PRECISION, MPI_MAX, comm, ierr)
    call MPI_Allreduce(ttot, tavg, nt, MPI_DOUBLE_PRECISION, MPI_SUM, comm, ierr)
    tavg = tavg/nproc
    nref = 0
    do n = 1, nt
      if (tname(n) == 'step') nref = n
    end do
    tref = 1._rp
    if (nref > 0) tref = max(tavg(nref), 1.e-30_rp)
    if (myid == 0) then
      open(newunit=iu, file=fname, status='replace', action='write')
      call put(6); call put(iu)
      close(iu)
    end if
  contains
    subroutine put(u)
      integer, intent(in) :: u
      integer :: m
      write(u,'(a)') ' ------------------------------------------------------------------------------------'
      write(u,'(a,i8,a,i6,a)') ' timers (', nsteps, ' steps, ', nproc, ' ranks)    times in s'
      write(u,'(a)') ' name                        calls    total(avg)    min        max     per step   % step'
      do m = 1, nt
        write(u,'(1x,a24,i10,4es11.3,f8.2)') tname(m), ncall(m), tavg(m), tmin(m), tmax(m), &
             tavg(m)/max(nsteps,1), 100*tavg(m)/tref
      end do
      write(u,'(a)') ' ------------------------------------------------------------------------------------'
    end subroutine put
  end subroutine timer_report
end module mod_timer
