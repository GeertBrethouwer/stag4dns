!-----------------------------------------------------------------------
! stag4dns -- parallel binary I/O (MPI-IO).  Each field is stored as a
! global Fortran-ordered array (nx, ny, nz) of real64, no header:
!   u : x-faces i,   y-centres j,       z-centres k
!   v : x-centres i, y-faces j (top face of cell j; v(ny)=0), z-centres k
!   w : x-centres,   y-centres,         z-faces k
!   p : cell centres
! A small text file <prefix>.hdr holds step, time and grid sizes.
!-----------------------------------------------------------------------
module mod_io
  use mpi
  use mod_types
  use mod_decomp
  implicit none
  private
  public :: write_field, read_field, write_header, read_header
contains
  subroutine field_io(fname, a, mode)
    character(len=*), intent(in) :: fname
    real(rp), intent(inout) :: a(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    character(len=1), intent(in) :: mode
    real(rp), allocatable :: buf(:,:,:)
    integer :: fh, ftype, ierr, amode
    integer(kind=MPI_OFFSET_KIND) :: disp
    allocate(buf(nxl, ny, nzl))
    call MPI_Type_create_subarray(3, [nx, ny, nz], [nxl, ny, nzl], [ioff, 0, koff], &
                                  MPI_ORDER_FORTRAN, MPI_DOUBLE_PRECISION, ftype, ierr)
    call MPI_Type_commit(ftype, ierr)
    disp = 0
    if (mode == 'w') then
      !$acc update self(a)
      buf(:,:,:) = a(1:nxl, 1:ny, 1:nzl)
      amode = ior(MPI_MODE_CREATE, MPI_MODE_WRONLY)
      call MPI_File_open(comm_cart, fname, amode, MPI_INFO_NULL, fh, ierr)
      if (ierr /= MPI_SUCCESS) call abort_run('cannot open '//trim(fname)//' for writing')
      call MPI_File_set_size(fh, 0_MPI_OFFSET_KIND, ierr)
      call MPI_File_set_view(fh, disp, MPI_DOUBLE_PRECISION, ftype, 'native', MPI_INFO_NULL, ierr)
      call MPI_File_write_all(fh, buf, nxl*ny*nzl, MPI_DOUBLE_PRECISION, MPI_STATUS_IGNORE, ierr)
    else
      call MPI_File_open(comm_cart, fname, MPI_MODE_RDONLY, MPI_INFO_NULL, fh, ierr)
      if (ierr /= MPI_SUCCESS) call abort_run('cannot open '//trim(fname)//' for reading')
      call MPI_File_set_view(fh, disp, MPI_DOUBLE_PRECISION, ftype, 'native', MPI_INFO_NULL, ierr)
      call MPI_File_read_all(fh, buf, nxl*ny*nzl, MPI_DOUBLE_PRECISION, MPI_STATUS_IGNORE, ierr)
      a(1:nxl, 1:ny, 1:nzl) = buf(:,:,:)
      !$acc update device(a)
    end if
    call MPI_File_close(fh, ierr)
    call MPI_Type_free(ftype, ierr)
    deallocate(buf)
  end subroutine field_io
  !
  subroutine write_field(fname, a)
    character(len=*), intent(in) :: fname
    real(rp), intent(inout) :: a(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    call field_io(fname, a, 'w')
  end subroutine write_field
  !
  subroutine read_field(fname, a)
    character(len=*), intent(in) :: fname
    real(rp), intent(inout) :: a(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    call field_io(fname, a, 'r')
  end subroutine read_field
  !
  subroutine write_header(fname, istep, time)
    character(len=*), intent(in) :: fname
    integer,  intent(in) :: istep
    real(rp), intent(in) :: time
    integer :: iu
    if (myid == 0) then
      open(newunit=iu, file=fname, status='replace', action='write')
      write(iu,*) istep, time, nx, ny, nz
      close(iu)
    end if
  end subroutine write_header
  !
  subroutine read_header(fname, istep, time)
    character(len=*), intent(in) :: fname
    integer,  intent(out) :: istep
    real(rp), intent(out) :: time
    integer :: iu, nx_, ny_, nz_, ios
    open(newunit=iu, file=fname, status='old', action='read', iostat=ios)
    if (ios /= 0) call abort_run('cannot open restart header '//trim(fname))
    read(iu,*) istep, time, nx_, ny_, nz_
    close(iu)
    if (nx_ /= nx .or. ny_ /= ny .or. nz_ /= nz) call abort_run('restart grid size mismatch')
  end subroutine read_header
end module mod_io
