!-----------------------------------------------------------------------
! stag4dns -- grid, metrics and wall-normal (y) operator tables
!
! y in [-1,1] (walls at y = -1, +1) is discretised in a uniform
! computational index space eta = j (face f at eta = f, cell centre c at
! eta = c-1/2) mapped to physical space by y = Y(eta): the faces are the
! ny grid points of HiCHAN (grid_type 'tanh': y = tanh(alpha(xi-1/2))/
! tanh(alpha/2), xi = f/(ny-1); 'uniform'; or 'file').  The metric
! h = dy/deta (= local grid spacing) multiplies the time derivative
! (Jacobian form), so the 4th-order Morinishi scheme carries over to the
! stretched direction with its conservation properties.
!
! Wall-normal operators are stored as banded tables  T(-nbmax:nbmax, row):
!   (T f)(row) = sum_m T(m,row) * f(row+m)
! Weights near the walls come from 4-point Fornberg stencils on the
! nearest available nodes (one-sided, wall Dirichlet values included
! where they are known).  Composite operators (Laplacians) are formed
! exactly by multiplying the elementary tables, so that the pressure
! Poisson operator equals Div*Grad to round-off (exact projection).
!-----------------------------------------------------------------------
module mod_grid
  use mod_types
  use mod_param,  only: lx, lz, grid_type, grid_alpha, grid_file
  use mod_decomp, only: nx, ny, nz, jlo, jhi, abort_run
  implicit none
  private
  public :: dx, dz, yc, yf, hc, hf, lyu, lyu_bc, lyv, dvt, gpt, lyp, gw_bot, gw_top, &
            lam_y_max, grid_init, grid_finalize, fdweights, kl_p, ku_p, build_scalar_op, interp_weights
  real(rp) :: dx, dz
  real(rp), allocatable :: yc(:), yf(:), hc(:), hf(:)            ! (jlo:jhi)
  real(rp), allocatable :: lyu(:,:), lyu_bc(:,:)  ! d2/dy2 at centres (u,w); bc(1/2,j): coeff. of bottom/top wall value
  real(rp), allocatable :: lyv(:,:)               ! d2/dy2 at faces (v)
  real(rp), allocatable :: dvt(:,:)               ! d/dy faces -> centres (continuity)
  real(rp), allocatable :: gpt(:,:)               ! d/dy centres -> faces (pressure gradient)
  real(rp), allocatable :: lyp(:,:)               ! Poisson operator dvt*gpt (centres)
  real(rp) :: gw_bot(0:nbmax), gw_top(0:nbmax)    ! du/dy at the walls: (0)=wall value, (n)=n-th centre from wall
  real(rp) :: lam_y_max                           ! Gershgorin bound of the y viscous operators
  integer  :: kl_p, ku_p                          ! actual lower/upper bandwidth of lyp
  ! elementary sparse operators (4 entries per row)
  integer,  allocatable :: gp_id(:,:), dv_id(:,:), gvc_id(:,:), gvf_id(:,:)
  real(rp), allocatable :: gp_w(:,:),  dv_w(:,:),  gvc_w(:,:),  gvf_w(:,:)
contains
  !
  ! analytic grids: y and dy/dxi at xi = eta/ncell in [0,1] (also outside, for ghost cells)
  pure function ymap(xi) result(y)
    real(rp), intent(in) :: xi
    real(rp) :: y
    if (trim(grid_type) == 'tanh') then
      y = tanh(grid_alpha*(xi-0.5_rp))/tanh(0.5_rp*grid_alpha)
    else
      y = -1._rp + 2._rp*xi
    end if
  end function ymap
  !
  pure function dymap(xi) result(d)
    real(rp), intent(in) :: xi
    real(rp) :: d
    if (trim(grid_type) == 'tanh') then
      d = grid_alpha*(1._rp - tanh(grid_alpha*(xi-0.5_rp))**2)/tanh(0.5_rp*grid_alpha)
    else
      d = 2._rp
    end if
  end function dymap
  !
  subroutine grid_init()
    integer :: j, iu, ios
    real(rp), allocatable :: ye(:)
    dx = lx/nx
    dz = lz/nz
    allocate(yc(jlo:jhi), yf(jlo:jhi), hc(jlo:jhi), hf(jlo:jhi))
    select case (trim(grid_type))
    case ('tanh', 'uniform')
      if (trim(grid_type) == 'tanh' .and. grid_alpha <= 0._rp) call abort_run('grid_alpha must be > 0')
      do j = jlo, jhi
        yf(j) = ymap(real(j,rp)/ny);        hf(j) = dymap(real(j,rp)/ny)/ny
        yc(j) = ymap((j-0.5_rp)/ny);        hc(j) = dymap((j-0.5_rp)/ny)/ny
      end do
      yf(0) = -1._rp; yf(ny) = 1._rp
    case ('file')
      ! ny+1 points (HiCHAN's ny) in [-1,1]; ghost faces by polynomial extrapolation, centres and
      ! metrics dy/deta from 6-point Fornberg stencils on the faces (5th-order accurate)
      allocate(ye(-6:ny+6))
      open(newunit=iu, file=trim(grid_file), status='old', action='read', iostat=ios)
      if (ios /= 0) call abort_run('cannot open grid file '//trim(grid_file))
      do j = 0, ny
        read(iu,*,iostat=ios) ye(j)
        if (ios /= 0) call abort_run('grid file too short')
      end do
      close(iu)
      ye(0) = -1._rp; ye(ny) = 1._rp
      do j = 0, ny-1
        if (ye(j+1) <= ye(j)) call abort_run('grid points must be strictly increasing')
      end do
      do j = 1, 6
        ye(-j)   = feval(real(-j,rp), 0, 5, 0)
        ye(ny+j) = feval(real(ny+j,rp), ny-5, ny, 0)
      end do
      do j = jlo, jhi
        yf(j) = ye(j); hf(j) = fnear(real(j,rp), 1)
        yc(j) = fnear(j-0.5_rp, 0); hc(j) = fnear(j-0.5_rp, 1)
      end do
      deallocate(ye)
    case default
      call abort_run('unknown grid_type '//trim(grid_type))
    end select
    call build_y_operators()
    !$acc enter data copyin(yc, yf, hc, hf, lyu, lyu_bc, lyv, dvt, gpt, lyp)
  contains
    ! value (m=0) or derivative (m=1) at eta from faces j0..j1 of ye
    real(rp) function feval(eta, j0, j1, m)
      real(rp), intent(in) :: eta
      integer, intent(in) :: j0, j1, m
      real(rp) :: x(0:j1-j0), c(0:j1-j0, 0:1)
      integer :: q
      do q = 0, j1-j0
        x(q) = real(j0+q, rp)
      end do
      call fdweights(eta, x, j1-j0+1, 1, c)
      feval = sum(c(:,m)*ye(j0:j1))
    end function feval
    ! 6 nearest faces (within the extended range)
    real(rp) function fnear(eta, m)
      real(rp), intent(in) :: eta
      integer, intent(in) :: m
      integer :: j0
      j0 = nint(eta) - 3
      j0 = max(-6, min(ny+1, j0))
      fnear = feval(eta, j0, j0+5, m)
    end function fnear
  end subroutine grid_init
  !
  subroutine grid_finalize()
    !$acc exit data delete(yc, yf, hc, hf, lyu, lyu_bc, lyv, dvt, gpt, lyp)
    deallocate(yc, yf, hc, hf, lyu, lyu_bc, lyv, dvt, gpt, lyp)
    deallocate(gp_id, gp_w, dv_id, dv_w, gvc_id, gvc_w, gvf_id, gvf_w)
  end subroutine grid_finalize
  !
  !---------------------------------------------------------------------
  ! Fornberg (1988) finite-difference weights: c(0:n-1,0:m), derivative
  ! orders 0..m at point z from nodes x(0:n-1)
  !---------------------------------------------------------------------
  subroutine fdweights(z, x, n, m, c)
    integer,  intent(in)  :: n, m
    real(rp), intent(in)  :: z, x(0:n-1)
    real(rp), intent(out) :: c(0:n-1, 0:m)
    real(rp) :: c1, c2, c3, c4, c5
    integer :: i, j, k, mn
    c1 = 1._rp; c4 = x(0)-z
    c = 0._rp; c(0,0) = 1._rp
    do i = 1, n-1
      mn = min(i, m); c2 = 1._rp; c5 = c4; c4 = x(i)-z
      do j = 0, i-1
        c3 = x(i)-x(j); c2 = c2*c3
        if (j == i-1) then
          do k = mn, 1, -1
            c(i,k) = c1*(k*c(i-1,k-1) - c5*c(i-1,k))/c2
          end do
          c(i,0) = -c1*c5*c(i-1,0)/c2
        end if
        do k = mn, 1, -1
          c(j,k) = (c4*c(j,k) - k*c(j,k-1))/c3
        end do
        c(j,0) = c4*c(j,0)/c3
      end do
      c1 = c2
    end do
  end subroutine fdweights
  !
  ! 4 nearest candidates to tpos and the first-derivative weights on them
  subroutine stencil4(tpos, ncand, cpos, cid, ids, w)
    real(rp), intent(in)  :: tpos
    integer,  intent(in)  :: ncand
    real(rp), intent(in)  :: cpos(ncand)
    integer,  intent(in)  :: cid(ncand)
    integer,  intent(out) :: ids(4)
    real(rp), intent(out) :: w(4)
    logical  :: used(ncand)
    real(rp) :: x(0:3), c(0:3,0:1), dmin, d
    integer  :: n, q, qbest
    used = .false.
    do n = 1, 4
      dmin = huge(1._rp); qbest = -1
      do q = 1, ncand
        if (used(q)) cycle
        d = abs(cpos(q)-tpos)
        if (d < dmin - 1.e-12_rp) then
          dmin = d; qbest = q
        end if
      end do
      used(qbest) = .true.
      ids(n) = cid(qbest); x(n-1) = cpos(qbest)
    end do
    call fdweights(tpos, x, 4, 1, c)
    w(:) = c(:,1)
  end subroutine stencil4
  !
  subroutine build_y_operators()
    ! candidate node sets (positions in index space)
    real(rp), allocatable :: posC(:), posCW(:), posF(:)
    integer,  allocatable :: idC(:), idCW(:), idF(:)
    integer :: c, f, n, q, id, g, m
    real(rp) :: a, b, s
    integer, parameter :: WB_OFF = 1, WT_OFF = 2     ! wall ids = ny+1, ny+2
    !
    allocate(posC(ny), idC(ny), posCW(ny+2), idCW(ny+2), posF(ny+1), idF(ny+1))
    do c = 1, ny
      posC(c) = c-0.5_rp; idC(c) = c
      posCW(c) = c-0.5_rp; idCW(c) = c
    end do
    posCW(ny+1) = 0._rp;           idCW(ny+1) = ny+WB_OFF
    posCW(ny+2) = real(ny,rp);     idCW(ny+2) = ny+WT_OFF
    do f = 0, ny
      posF(f+1) = real(f,rp); idF(f+1) = f
    end do
    !
    allocate(gp_id(4,1:ny-1), gp_w(4,1:ny-1), dv_id(4,1:ny), dv_w(4,1:ny), &
             gvc_id(4,0:ny), gvc_w(4,0:ny), gvf_id(4,1:ny-1), gvf_w(4,1:ny-1))
    ! pressure gradient: centres -> interior faces (no wall data)
    do f = 1, ny-1
      call stencil4(real(f,rp), ny, posC, idC, gp_id(:,f), gp_w(:,f))
      gp_w(:,f) = gp_w(:,f)/hf(f)
    end do
    ! divergence: faces (incl. walls, v=0 there) -> centres
    do c = 1, ny
      call stencil4(c-0.5_rp, ny+1, posF, idF, dv_id(:,c), dv_w(:,c))
      dv_w(:,c) = dv_w(:,c)/hc(c)
    end do
    ! viscous gradient of u,w: centres + wall values -> faces 0..ny
    do f = 0, ny
      call stencil4(real(f,rp), ny+2, posCW, idCW, gvc_id(:,f), gvc_w(:,f))
      gvc_w(:,f) = gvc_w(:,f)/hf(f)
    end do
    ! viscous gradient of dv/dy: centres + wall values (dv/dy=0 at walls) -> faces 1..ny-1
    do f = 1, ny-1
      call stencil4(real(f,rp), ny+2, posCW, idCW, gvf_id(:,f), gvf_w(:,f))
      gvf_w(:,f) = gvf_w(:,f)/hf(f)
    end do
    !
    allocate(lyu(-nbmax:nbmax,1:ny), lyu_bc(2,1:ny), lyv(-nbmax:nbmax,0:ny), &
             dvt(-nbmax:nbmax,1:ny), gpt(-nbmax:nbmax,0:ny), lyp(-nbmax:nbmax,1:ny))
    lyu = 0; lyu_bc = 0; lyv = 0; dvt = 0; gpt = 0; lyp = 0
    ! elementary tables
    do c = 1, ny
      do n = 1, 4
        m = dv_id(n,c) - c
        call chk(m); dvt(m,c) = dvt(m,c) + dv_w(n,c)
      end do
    end do
    do f = 1, ny-1
      do n = 1, 4
        m = gp_id(n,f) - f
        call chk(m); gpt(m,f) = gpt(m,f) + gp_w(n,f)
      end do
    end do
    ! u,w viscous operator: Lyu = Dv o Gvc  (rows: centres)
    do c = 1, ny
      do n = 1, 4
        g = dv_id(n,c); a = dv_w(n,c)              ! face g
        do q = 1, 4
          id = gvc_id(q,g); b = gvc_w(q,g)
          if (id == ny+WB_OFF) then
            lyu_bc(1,c) = lyu_bc(1,c) + a*b
          else if (id == ny+WT_OFF) then
            lyu_bc(2,c) = lyu_bc(2,c) + a*b
          else
            m = id - c; call chk(m); lyu(m,c) = lyu(m,c) + a*b
          end if
        end do
      end do
    end do
    ! v viscous operator: Lyv = Gvf o Dv  (rows: interior faces)
    do f = 1, ny-1
      do n = 1, 4
        id = gvf_id(n,f); a = gvf_w(n,f)
        if (id > ny) cycle                          ! wall node: dv/dy = 0
        do q = 1, 4
          g = dv_id(q,id); b = dv_w(q,id)           ! face g
          if (g == 0 .or. g == ny) cycle            ! v = 0 at the walls
          m = g - f; call chk(m); lyv(m,f) = lyv(m,f) + a*b
        end do
      end do
    end do
    ! Poisson operator: Lyp = Dv o Gp  (rows: centres)
    do c = 1, ny
      do n = 1, 4
        g = dv_id(n,c); a = dv_w(n,c)
        if (g == 0 .or. g == ny) cycle              ! no pressure correction of wall velocity
        do q = 1, 4
          id = gp_id(q,g); b = gp_w(q,g)
          m = id - c; call chk(m); lyp(m,c) = lyp(m,c) + a*b
        end do
      end do
    end do
    kl_p = 0; ku_p = 0
    do c = 1, ny
      do m = -nbmax, nbmax
        if (lyp(m,c) /= 0._rp) then
          kl_p = max(kl_p, -m); ku_p = max(ku_p, m)
        end if
      end do
    end do
    ! wall-gradient stencils (statistics / wall shear stress)
    gw_bot = 0; gw_top = 0
    do q = 1, 4
      id = gvc_id(q,0)
      if (id == ny+WB_OFF) then
        gw_bot(0) = gw_bot(0) + gvc_w(q,0)
      else
        gw_bot(id) = gw_bot(id) + gvc_w(q,0)
      end if
      id = gvc_id(q,ny)
      if (id == ny+WT_OFF) then
        gw_top(0) = gw_top(0) + gvc_w(q,ny)
      else
        gw_top(ny+1-id) = gw_top(ny+1-id) + gvc_w(q,ny)
      end if
    end do
    ! Gershgorin bound for the explicit viscous time-step limit
    lam_y_max = 0
    do c = 1, ny
      s = sum(abs(lyu(:,c))); lam_y_max = max(lam_y_max, s)
    end do
    do f = 1, ny-1
      s = sum(abs(lyv(:,f))); lam_y_max = max(lam_y_max, s)
    end do
    deallocate(posC, idC, posCW, idCW, posF, idF)
  contains
    subroutine chk(mm)
      integer, intent(in) :: mm
      if (abs(mm) > nbmax) call abort_run('y-operator bandwidth exceeds nbmax')
    end subroutine chk
  end subroutine build_y_operators
  !
  ! 4-point interpolation weights (physical y) from the nearest of the given nodes to target yt
  subroutine interp_weights(yt, n, ynodes, idx, w)
    real(rp), intent(in)  :: yt, ynodes(n)
    integer,  intent(in)  :: n
    integer,  intent(out) :: idx(4)
    real(rp), intent(out) :: w(4)
    logical  :: used(n)
    real(rp) :: x(0:3), c(0:3,0:1), dmin, d
    integer  :: k, q, qb
    used = .false.
    do k = 1, 4
      dmin = huge(1._rp); qb = 1
      do q = 1, n
        if (used(q)) cycle
        d = abs(ynodes(q) - yt)
        if (d < dmin) then
          dmin = d; qb = q
        end if
      end do
      used(qb) = .true.; idx(k) = qb; x(k-1) = ynodes(qb)
    end do
    call fdweights(yt, x, 4, 1, c)
    w(:) = c(:,0)
  end subroutine interp_weights
  !
  ! wall-normal diffusion operator of a scalar with bottom/top boundary type 'D' (value) or
  ! 'N' (gradient ds/dy):  (Ly s)(c) = sum_m tab(m,c) s(c+m) + tabbc(1,c)*bot + tabbc(2,c)*top
  ! Ly = Dv o Gs, Gs at the faces: wall faces from the wall value ('D', one-sided stencil incl. the
  ! wall node) or the given gradient ('N'); interior faces with the wall node of a 'D' wall in
  ! the stencil, centre-only stencils next to an 'N' wall
  subroutine build_scalar_op(bcb, bct, tab, tabbc)
    character(len=1), intent(in) :: bcb, bct
    real(rp), intent(out) :: tab(-nbmax:nbmax,1:ny), tabbc(2,1:ny)
    integer  :: c, n, q, g, id, m
    real(rp) :: a, b
    character(len=1) :: bc
    tab = 0; tabbc = 0
    do c = 1, ny
      do n = 1, 4
        g = dv_id(n,c); a = dv_w(n,c)                ! face g
        bc = bcb
        if (g > ny/2) bc = bct
        if (g == 0 .or. g == ny) then
          if (bc == 'N') then                        ! prescribed gradient at the wall face
            if (g == 0) tabbc(1,c) = tabbc(1,c) + a
            if (g == ny) tabbc(2,c) = tabbc(2,c) + a
            cycle
          end if
        end if
        if (bc == 'D') then
          do q = 1, 4
            id = gvc_id(q,g); b = gvc_w(q,g)
            if (id == ny+1) then
              tabbc(1,c) = tabbc(1,c) + a*b
            else if (id == ny+2) then
              tabbc(2,c) = tabbc(2,c) + a*b
            else
              m = id - c; tab(m,c) = tab(m,c) + a*b
            end if
          end do
        else
          do q = 1, 4
            id = gp_id(q,g); b = gp_w(q,g)
            m = id - c; tab(m,c) = tab(m,c) + a*b
          end do
        end if
      end do
    end do
  end subroutine build_scalar_op
end module mod_grid
