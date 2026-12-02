!-----------------------------------------------------------------------
! stag4dns -- restart files as in HiCHAN: <base>.bin + <base>.hdr
!
! <base>.bin : the fields u, v, w, p, s_1 .. s_nscal one after the other,
!              each a global Fortran-ordered real64 array (nx, ny-1, nz)
!              (ny-1 = number of cells; staggered positions:
!               u x-faces, v y-faces j = 1..ny-1 (top face of cell j; the
!               last one is the top wall, v = 0), w z-faces, p, s centres)
! <base>.hdr : text: a comment line and
!              nx ny nz nscal lx lz time istep dt grid_type grid_alpha
!              (ny = points incl. the walls, as in the input)
! Parallel MPI-IO with subarray views; written to <base>.bin.tmp and
! renamed afterwards, so that a restart file is never left half written.
!-----------------------------------------------------------------------
module mod_io
  use mpi
  use mod_types
  use mod_decomp
  implicit none
  private
  public :: restart_write, restart_read, make_dir
contains
  subroutine make_dir(dname)
    character(len=*), intent(in) :: dname
    integer :: ierr
    if (myid == 0) call execute_command_line('mkdir -p '//trim(dname))
    call MPI_Barrier(MPI_COMM_WORLD, ierr)
  end subroutine make_dir
  !
  subroutine field_io(fh, k, a, mode)
    integer, intent(in) :: fh, k
    real(rp), intent(inout) :: a(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    character(len=1), intent(in) :: mode
    real(rp), allocatable :: buf(:,:,:)
    integer :: ftype, ierr
    integer(kind=MPI_OFFSET_KIND) :: disp
    allocate(buf(nxl, ny, nzl))
    call MPI_Type_create_subarray(3, [nx, ny, nz], [nxl, ny, nzl], [ioff, 0, koff], &
                                  MPI_ORDER_FORTRAN, MPI_DOUBLE_PRECISION, ftype, ierr)
    call MPI_Type_commit(ftype, ierr)
    disp = int(k, MPI_OFFSET_KIND)*int(nx, MPI_OFFSET_KIND)*int(ny, MPI_OFFSET_KIND)*int(nz, MPI_OFFSET_KIND)*8
    call MPI_File_set_view(fh, disp, MPI_DOUBLE_PRECISION, ftype, 'native', MPI_INFO_NULL, ierr)
    if (mode == 'w') then
      !$acc update self(a)
      buf(:,:,:) = a(1:nxl, 1:ny, 1:nzl)
      call MPI_File_write_all(fh, buf, nxl*ny*nzl, MPI_DOUBLE_PRECISION, MPI_STATUS_IGNORE, ierr)
    else
      call MPI_File_read_all(fh, buf, nxl*ny*nzl, MPI_DOUBLE_PRECISION, MPI_STATUS_IGNORE, ierr)
      a(1:nxl, 1:ny, 1:nzl) = buf(:,:,:)
      !$acc update device(a)
    end if
    call MPI_Type_free(ftype, ierr)
    deallocate(buf)
  end subroutine field_io
  !
  subroutine restart_write(base, time, istep, dt, u, v, w, p, sc, nscal, lx, lz, grid_type, grid_alpha)
    character(len=*), intent(in) :: base, grid_type
    real(rp), intent(in) :: time, dt, lx, lz, grid_alpha
    integer,  intent(in) :: istep, nscal
    real(rp), intent(inout), dimension(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng) :: u, v, w, p
    real(rp), intent(inout) :: sc(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng, *)
    integer :: fh, ierr, n, iu
    call MPI_File_open(comm_cart, trim(base)//'.bin.tmp', ior(MPI_MODE_CREATE, MPI_MODE_WRONLY), &
                       MPI_INFO_NULL, fh, ierr)
    if (ierr /= MPI_SUCCESS) call abort_run('cannot open '//trim(base)//'.bin.tmp for writing')
    call MPI_File_set_size(fh, 0_MPI_OFFSET_KIND, ierr)
    call field_io(fh, 0, u, 'w'); call field_io(fh, 1, v, 'w')
    call field_io(fh, 2, w, 'w'); call field_io(fh, 3, p, 'w')
    do n = 1, nscal
      call field_io(fh, 3+n, sc(:,:,:,n), 'w')
    end do
    call MPI_File_close(fh, ierr)
    if (myid == 0) then
      open(newunit=iu, file=trim(base)//'.hdr.tmp', status='replace', action='write')
      write(iu,'(a)') '# stag4dns restart: nx ny nz nscal lx lz time istep dt grid_type grid_alpha'
      write(iu,*) nx, ny+1, nz, nscal, lx, lz, time, istep, dt, ' ', trim(grid_type), grid_alpha
      close(iu)
      call execute_command_line('mv -f '//trim(base)//'.bin.tmp '//trim(base)//'.bin && mv -f '// &
                                trim(base)//'.hdr.tmp '//trim(base)//'.hdr')
    end if
    call MPI_Barrier(MPI_COMM_WORLD, ierr)
  end subroutine restart_write
  !
  ! reads <base>.hdr/.bin; scalars that are not in the file (nscal_file < nscal) are left unchanged
  subroutine restart_read(base, time, istep, dt, u, v, w, p, sc, nscal, nscal_file)
    character(len=*), intent(in) :: base
    real(rp), intent(out) :: time, dt
    integer,  intent(out) :: istep, nscal_file
    integer,  intent(in)  :: nscal
    real(rp), intent(inout), dimension(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng) :: u, v, w, p
    real(rp), intent(inout) :: sc(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng, *)
    integer :: fh, ierr, n, iu, ios, nx_, ny_, nz_
    character(len=256) :: line
    open(newunit=iu, file=trim(base)//'.hdr', status='old', action='read', iostat=ios)
    if (ios /= 0) call abort_run('cannot open restart header '//trim(base)//'.hdr')
    read(iu,'(a)') line
    read(iu,*,iostat=ios) nx_, ny_, nz_, nscal_file, line, line, time, istep, dt
    close(iu)
    if (ios /= 0) call abort_run('cannot read restart header '//trim(base)//'.hdr')
    if (nx_ /= nx .or. ny_ /= ny+1 .or. nz_ /= nz) call abort_run('restart file: grid size differs from input')
    call MPI_File_open(comm_cart, trim(base)//'.bin', MPI_MODE_RDONLY, MPI_INFO_NULL, fh, ierr)
    if (ierr /= MPI_SUCCESS) call abort_run('cannot open '//trim(base)//'.bin')
    call field_io(fh, 0, u, 'r'); call field_io(fh, 1, v, 'r')
    call field_io(fh, 2, w, 'r'); call field_io(fh, 3, p, 'r')
    do n = 1, min(nscal, nscal_file)
      call field_io(fh, 3+n, sc(:,:,:,n), 'r')
    end do
    call MPI_File_close(fh, ierr)
  end subroutine restart_read
end module mod_io
