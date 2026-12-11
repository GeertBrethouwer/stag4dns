!-----------------------------------------------------------------------
! CUDA Fortran test kernel (switch mom_cuf in &parallel, build with make ... CUF=1): the whole
! right-hand side of the u-equation (convective and viscous terms, and in the fused mode 1 the
! pressure gradient and the update), as an alternative to the OpenACC kernel of mod_rhs (mom_u.inc).
!
! A block of TX x TY threads (x, y), one point each, steps through kc consecutive z planes ("2.5D"
! tiling). Per plane k the block holds in shared memory
!   su: u of plane k,   i-3..i+3, j-4..j+4   (x and y stencils of u, y-band operator lyu)
!   sv: v of plane k,   i-1..i+2, j-2..j+1   -> sg: v interpolated in x at the y-faces (once per face)
!   sw: w of plane k+1, i-1..i+2             (w interpolated in x at z-face k+1)
!   sp: p of plane k,   i-1..i+2             (pressure gradient, mode 1)
! and each thread keeps u(i,j,k-3..k+3) and the x-interpolated w at the z-faces k-2..k+1 in registers.
! Software pipelining: the global loads of plane k+1 (into registers q*) are issued before the
! computation of plane k and stored into shared memory at the start of the next plane, so that their
! latency overlaps the arithmetic. Each thread loads fixed tile entries with indices computed once;
! global indices beyond the arrays are clamped (those entries are used only by threads outside the
! domain, whose results are not stored).
! The arithmetic is that of mom_u_c.inc and mom_u_v.inc (same order of operations).
!
! scal_kernel (switch scal_cuf): the scalar right-hand side of scalar_rhs (mod_scalar, scal_rhs.inc),
! modes 0 and 1, with the same tiling: shared memory holds s of plane k (i-3..i+3, j-4..j+4), u of
! plane k (i-2..i+1, row j) and v of plane k (column i, j-2..j+1); s(k-3..k+3) and w(k-2..k+1) of the
! thread's point are kept in registers.
!-----------------------------------------------------------------------
module mod_cuf
#ifdef _CUF
  use cudafor
  use mod_types, only: rp, ng, nbmax, a1, a3, b1, b3, l0, l1, l2, l3
  implicit none
  private
  public :: mom_u_cuf, scal_cuf_run
  ! tile TX x TY (TX >= 6, TY >= 2*HY); HY: y-halo of u (the y-band operator, nbmax >= 3)
  ! (TX*TY = 512 = the launch bound of mom_u_kernel: at most 128 registers per thread)
  integer, parameter :: TX = 32, TY = 16, HY = nbmax
  logical :: launched = .false., slaunched = .false.
contains
  !
  attributes(global) launch_bounds(512, 1) subroutine mom_u_kernel(u, v, w, p, ru, ruo, hc, lyu, lyu_bc, &
      nxl, ny, nzl, jlo, jhi, kc, mode, idx, idz, idx2, idz2, nu, fx, uwb, uwt, yvis, gdt, zdt, cexp, ctot, pgx)
    integer,  value :: nxl, ny, nzl, jlo, jhi, kc, mode
    real(rp), value :: idx, idz, idx2, idz2, nu, fx, uwb, uwt, yvis, gdt, zdt, cexp, ctot, pgx
    real(rp), device, intent(in)    :: u(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    real(rp), device, intent(in)    :: v(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    real(rp), device, intent(in)    :: w(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    real(rp), device, intent(in)    :: p(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    real(rp), device, intent(inout) :: ru(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    real(rp), device, intent(inout) :: ruo(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    real(rp), device, intent(in)    :: hc(jlo:jhi), lyu(-nbmax:nbmax, 1:ny), lyu_bc(2, 1:ny)
    real(rp), shared :: su(-2:TX+3, 1-HY:TY+HY), sv(0:TX+2, -1:TY+1), sg(1:TX, -1:TY+1)
    real(rp), shared :: sw(0:TX+2, 1:TY), sp(0:TX+2, 1:TY), sl(-nbmax:nbmax, 1:TY)
    integer  :: ti, tj, i0, j0, i, j, ic, jc, k, ks, ke, m
    integer  :: ga1, ga2, gb1, gb2, gc1, gc2, gd1, gd2, ge
    logical  :: act, fused, xu2, yu2, xv2, yv2
    real(rp) :: qu1, qu2, qu3, qu4, qv1, qv2, qv3, qv4, qw1, qw2, qp1, qp2, qn, qo, ro
    real(rp) :: um3, um2, um1, u0, up1, up2, up3, wm2, wm1, w0, wp1, hcj, vbj
    real(rp) :: fm3, fm1, fp1, fp3, cx, cy, cz, cnv, vl, lap, rn
    !
    ti = threadIdx%x; tj = threadIdx%y
    i0 = (blockIdx%x-1)*TX; j0 = (blockIdx%y-1)*TY        ! the thread's point: i = i0+ti, j = j0+tj
    i = i0+ti; j = j0+tj
    ks = (blockIdx%z-1)*kc + 1; ke = min(ks+kc-1, nzl)
    act = (i <= nxl .and. j <= ny)
    fused = (mode == 1)
    ic = min(i, nxl); jc = min(j, ny)
    ! tile entries loaded by this thread: su (ti-3, tj-HY) [+TX if xu2] x [+TY if yu2],
    ! sv (ti-1, tj-2) [+TX if xv2] x [+TY if yv2], sw and sp (ti-1, tj) [+TX if xv2]
    xu2 = (ti-3+TX <= TX+3); yu2 = (tj-HY+TY <= TY+HY)
    xv2 = (ti-1+TX <= TX+2); yv2 = (tj-2+TY <= TY+1)
    ga1 = min(i0+ti-3, nxl+ng); ga2 = min(i0+ti-3+TX, nxl+ng)
    gb1 = min(j0+tj-HY, jhi);   gb2 = min(j0+tj-HY+TY, jhi)
    gc1 = min(i0+ti-1, nxl+ng); gc2 = min(i0+ti-1+TX, nxl+ng)
    gd1 = min(j0+tj-2, jhi);    gd2 = min(j0+tj-2+TY, jhi)
    ge  = min(j0+tj, jhi)
    qu2 = 0; qu3 = 0; qu4 = 0; qv2 = 0; qv3 = 0; qv4 = 0; qw2 = 0; qp1 = 0; qp2 = 0; qo = 0
    ! y-operator of the tile rows (in shared memory), wall term
    if (ti <= 2*nbmax+1) sl(ti-1-nbmax, tj) = lyu(ti-1-nbmax, jc)
    hcj = hc(jc)
    vbj = lyu_bc(1,jc)*uwb + lyu_bc(2,jc)*uwt
    ! registers before plane ks: u(ks-3..ks+2), x-interpolated w at the z-faces ks-2..ks
    um3 = 0; wm2 = 0
    um2 = u(ic,jc,ks-3); um1 = u(ic,jc,ks-2); u0 = u(ic,jc,ks-1)
    up1 = u(ic,jc,ks);   up2 = u(ic,jc,ks+1); up3 = u(ic,jc,ks+2)
    wm1 = b1*(w(ic,jc,ks-2)+w(ic+1,jc,ks-2)) - b3*(w(ic-1,jc,ks-2)+w(ic+2,jc,ks-2))
    w0  = b1*(w(ic,jc,ks-1)+w(ic+1,jc,ks-1)) - b3*(w(ic-1,jc,ks-1)+w(ic+2,jc,ks-1))
    wp1 = b1*(w(ic,jc,ks  )+w(ic+1,jc,ks  )) - b3*(w(ic-1,jc,ks  )+w(ic+2,jc,ks  ))
    ! loads of plane ks
    qn = u(ic,jc,ks+3)
    qu1 = u(ga1,gb1,ks)
    if (xu2) qu2 = u(ga2,gb1,ks)
    if (yu2) qu3 = u(ga1,gb2,ks)
    if (xu2 .and. yu2) qu4 = u(ga2,gb2,ks)
    qv1 = v(gc1,gd1,ks)
    if (xv2) qv2 = v(gc2,gd1,ks)
    if (yv2) qv3 = v(gc1,gd2,ks)
    if (xv2 .and. yv2) qv4 = v(gc2,gd2,ks)
    qw1 = w(gc1,ge,ks+1)
    if (xv2) qw2 = w(gc2,ge,ks+1)
    if (fused) then
      qp1 = p(gc1,ge,ks)
      if (xv2) qp2 = p(gc2,ge,ks)
      qo = ruo(ic,jc,ks)
    end if
    !
    do k = ks, ke
      call syncthreads()      ! the previous plane is no longer read
      su(ti-3,tj-HY) = qu1
      if (xu2) su(ti-3+TX,tj-HY) = qu2
      if (yu2) su(ti-3,tj-HY+TY) = qu3
      if (xu2 .and. yu2) su(ti-3+TX,tj-HY+TY) = qu4
      sv(ti-1,tj-2) = qv1
      if (xv2) sv(ti-1+TX,tj-2) = qv2
      if (yv2) sv(ti-1,tj-2+TY) = qv3
      if (xv2 .and. yv2) sv(ti-1+TX,tj-2+TY) = qv4
      sw(ti-1,tj) = qw1
      if (xv2) sw(ti-1+TX,tj) = qw2
      sp(ti-1,tj) = qp1
      if (xv2) sp(ti-1+TX,tj) = qp2
      um3 = um2; um2 = um1; um1 = u0; u0 = up1; up1 = up2; up2 = up3; up3 = qn
      ro = qo
      call syncthreads()
      ! issue the loads of plane k+1 (used in the next pass)
      if (k < ke) then
        qn = u(ic,jc,k+4)
        qu1 = u(ga1,gb1,k+1)
        if (xu2) qu2 = u(ga2,gb1,k+1)
        if (yu2) qu3 = u(ga1,gb2,k+1)
        if (xu2 .and. yu2) qu4 = u(ga2,gb2,k+1)
        qv1 = v(gc1,gd1,k+1)
        if (xv2) qv2 = v(gc2,gd1,k+1)
        if (yv2) qv3 = v(gc1,gd2,k+1)
        if (xv2 .and. yv2) qv4 = v(gc2,gd2,k+1)
        qw1 = w(gc1,ge,k+2)
        if (xv2) qw2 = w(gc2,ge,k+2)
        if (fused) then
          qp1 = p(gc1,ge,k+1)
          if (xv2) qp2 = p(gc2,ge,k+1)
          qo = ruo(ic,jc,k+1)
        end if
      end if
      ! v interpolated in x at the y-faces of the tile (each face once)
      sg(ti,tj-2) = b1*(sv(ti,tj-2)+sv(ti+1,tj-2)) - b3*(sv(ti-1,tj-2)+sv(ti+2,tj-2))
      if (yv2) sg(ti,tj-2+TY) = b1*(sv(ti,tj-2+TY)+sv(ti+1,tj-2+TY)) - b3*(sv(ti-1,tj-2+TY)+sv(ti+2,tj-2+TY))
      call syncthreads()
      ! ---------------- plane k
      wm2 = wm1; wm1 = w0; w0 = wp1
      wp1 = b1*(sw(ti,tj)+sw(ti+1,tj)) - b3*(sw(ti-1,tj)+sw(ti+2,tj))
      ! --- convective term, x
      fm3 = b1*(su(ti-2,tj)+su(ti-1,tj)) - b3*(su(ti-3,tj)+su(ti  ,tj))
      fm1 = b1*(su(ti-1,tj)+su(ti  ,tj)) - b3*(su(ti-2,tj)+su(ti+1,tj))
      fp1 = b1*(su(ti  ,tj)+su(ti+1,tj)) - b3*(su(ti-1,tj)+su(ti+2,tj))
      fp3 = b1*(su(ti+1,tj)+su(ti+2,tj)) - b3*(su(ti  ,tj)+su(ti+3,tj))
      cx = a1*(fp1*(u0+su(ti+1,tj)) - fm1*(su(ti-1,tj)+u0)) &
         - a3*(fp3*(u0+su(ti+3,tj)) - fm3*(su(ti-3,tj)+u0))
      cx = 0.5_rp*cx*idx
      ! --- y
      fm3 = sg(ti,tj-2); fm1 = sg(ti,tj-1); fp1 = sg(ti,tj); fp3 = sg(ti,tj+1)
      cy = a1*(fp1*(u0+su(ti,tj+1)) - fm1*(su(ti,tj-1)+u0)) &
         - a3*(fp3*(u0+su(ti,tj+3)) - fm3*(su(ti,tj-3)+u0))
      cy = 0.5_rp*cy/hcj
      ! --- z
      cz = a1*(w0*(u0+up1) - wm1*(um1+u0)) - a3*(wp1*(u0+up3) - wm2*(um3+u0))
      cz = 0.5_rp*cz*idz
      cnv = cx+cy+cz
      ! --- viscous
      vl = 0._rp
      do m = -nbmax, nbmax
        vl = vl + sl(m,tj)*su(ti,tj+m)
      end do
      lap = (l0*u0 + l1*(su(ti+1,tj)+su(ti-1,tj)) + l2*(su(ti+2,tj)+su(ti-2,tj)) &
             + l3*(su(ti+3,tj)+su(ti-3,tj)))*idx2 &
          + (l0*u0 + l1*(up1+um1) + l2*(up2+um2) + l3*(up3+um3))*idz2 + yvis*(vl + vbj)
      rn = -cnv + nu*lap + fx
      if (act) then
        if (fused) then
          ru(i,j,k) = u0 + gdt*rn + zdt*ro + cexp*vl + ctot*vbj &
                    - pgx*(a1*(sp(ti+1,tj)-sp(ti,tj)) - a3*(sp(ti+2,tj)-sp(ti-1,tj)))
          ruo(i,j,k) = rn
        else
          ru(i,j,k) = rn
        end if
      end if
    end do
  end subroutine mom_u_kernel
  !
  ! launch on the stream of the synchronous OpenACC constructs (ordered with the OpenACC kernels);
  ! called inside !$acc host_data use_device(u, v, w, p, ru, ruo, hc, lyu, lyu_bc)
  subroutine mom_u_cuf(u, v, w, p, ru, ruo, hc, lyu, lyu_bc, nxl, ny, nzl, jlo, jhi, kchunk, mode, &
                       idx, idz, idx2, idz2, nu, fx, uwb, uwt, yvis, gdt, zdt, cexp, ctot, pgx)
    use openacc, only: acc_get_cuda_stream, acc_async_sync
    integer,  intent(in) :: nxl, ny, nzl, jlo, jhi, kchunk, mode
    real(rp), intent(in) :: idx, idz, idx2, idz2, nu, fx, uwb, uwt, yvis, gdt, zdt, cexp, ctot, pgx
    real(rp), device :: u(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng), v(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    real(rp), device :: w(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng), p(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    real(rp), device :: ru(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng), ruo(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    real(rp), device :: hc(jlo:jhi), lyu(-nbmax:nbmax, 1:ny), lyu_bc(2, 1:ny)
    integer(kind=cuda_stream_kind) :: st
    type(dim3) :: grid, tblock
    integer :: kc, ierr
    kc = kchunk; if (kc <= 1) kc = 16
    st = acc_get_cuda_stream(acc_async_sync)
    tblock = dim3(TX, TY, 1)
    grid = dim3((nxl+TX-1)/TX, (ny+TY-1)/TY, (nzl+kc-1)/kc)
    call mom_u_kernel<<<grid, tblock, 0, st>>>(u, v, w, p, ru, ruo, hc, lyu, lyu_bc, nxl, ny, nzl, jlo, jhi, &
      kc, mode, idx, idz, idx2, idz2, nu, fx, uwb, uwt, yvis, gdt, zdt, cexp, ctot, pgx)
    if (.not. launched) then
      launched = .true.
      ierr = cudaGetLastError()
      if (ierr /= cudaSuccess) write(*,'(2a)') 'mom_u_cuf: launch failed: ', trim(cudaGetErrorString(ierr))
    end if
  end subroutine mom_u_cuf
  !
  attributes(global) launch_bounds(512, 1) subroutine scal_kernel(u, v, w, s, rs, rso, hc, tab, tabbc, &
      nxl, ny, nzl, jlo, jhi, kc, mode, idx, idz, idx2, idz2, kappa, qc, qu, vb, vt, yvis, gdt, zdt, cexp, ctot)
    integer,  value :: nxl, ny, nzl, jlo, jhi, kc, mode
    real(rp), value :: idx, idz, idx2, idz2, kappa, qc, qu, vb, vt, yvis, gdt, zdt, cexp, ctot
    real(rp), device, intent(in)    :: u(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    real(rp), device, intent(in)    :: v(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    real(rp), device, intent(in)    :: w(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    real(rp), device, intent(in)    :: s(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    real(rp), device, intent(inout) :: rs(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    real(rp), device, intent(inout) :: rso(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    real(rp), device, intent(in)    :: hc(jlo:jhi), tab(-nbmax:nbmax, 1:ny), tabbc(2, 1:ny)
    real(rp), shared :: ss(-2:TX+3, 1-HY:TY+HY), su(-1:TX+1, 1:TY), sv(1:TX, -1:TY+1), sl(-nbmax:nbmax, 1:TY)
    integer  :: ti, tj, i0, j0, i, j, ic, jc, k, ks, ke, m
    integer  :: ga1, ga2, gb1, gb2, gf1, gf2, gi, gd1, gd2, ge
    logical  :: act, fused, xs2, ys2, xu2, yv2
    real(rp) :: qs1, qs2, qs3, qs4, qu1, qu2, qv1, qv2, qw, qn, qo, ro
    real(rp) :: sm3, sm2, sm1, s0, sp1, sp2, sp3, wm2, wm1, w0, wp1, hcj, vbj
    real(rp) :: cx, cy, cz, vl, lap, uc, rn, a, t, q
    !
    ti = threadIdx%x; tj = threadIdx%y
    i0 = (blockIdx%x-1)*TX; j0 = (blockIdx%y-1)*TY        ! the thread's point: i = i0+ti, j = j0+tj
    i = i0+ti; j = j0+tj
    ks = (blockIdx%z-1)*kc + 1; ke = min(ks+kc-1, nzl)
    act = (i <= nxl .and. j <= ny)
    fused = (mode == 1)
    ic = min(i, nxl); jc = min(j, ny)
    ! tile entries loaded by this thread: ss (ti-3, tj-HY) [+TX if xs2] x [+TY if ys2],
    ! su (ti-2, tj) [+TX if xu2], sv (ti, tj-2) [+TY if yv2]
    xs2 = (ti-3+TX <= TX+3); ys2 = (tj-HY+TY <= TY+HY)
    xu2 = (ti-2+TX <= TX+1); yv2 = (tj-2+TY <= TY+1)
    ga1 = min(i0+ti-3, nxl+ng); ga2 = min(i0+ti-3+TX, nxl+ng)
    gb1 = min(j0+tj-HY, jhi);   gb2 = min(j0+tj-HY+TY, jhi)
    gf1 = min(i0+ti-2, nxl+ng); gf2 = min(i0+ti-2+TX, nxl+ng)
    gi  = min(i0+ti, nxl+ng)
    gd1 = min(j0+tj-2, jhi);    gd2 = min(j0+tj-2+TY, jhi)
    ge  = min(j0+tj, jhi)
    qs2 = 0; qs3 = 0; qs4 = 0; qu2 = 0; qv2 = 0; qo = 0
    ! y-operator of the tile rows (in shared memory), wall term
    if (ti <= 2*nbmax+1) sl(ti-1-nbmax, tj) = tab(ti-1-nbmax, jc)
    hcj = hc(jc)
    vbj = tabbc(1,jc)*vb + tabbc(2,jc)*vt
    ! registers before plane ks: s(ks-3..ks+2), w(ks-2..ks)
    sm3 = 0; wm2 = 0
    sm2 = s(ic,jc,ks-3); sm1 = s(ic,jc,ks-2); s0 = s(ic,jc,ks-1)
    sp1 = s(ic,jc,ks);   sp2 = s(ic,jc,ks+1); sp3 = s(ic,jc,ks+2)
    wm1 = w(ic,jc,ks-2); w0 = w(ic,jc,ks-1); wp1 = w(ic,jc,ks)
    ! loads of plane ks
    qn = s(ic,jc,ks+3)
    qw = w(ic,jc,ks+1)
    qs1 = s(ga1,gb1,ks)
    if (xs2) qs2 = s(ga2,gb1,ks)
    if (ys2) qs3 = s(ga1,gb2,ks)
    if (xs2 .and. ys2) qs4 = s(ga2,gb2,ks)
    qu1 = u(gf1,ge,ks)
    if (xu2) qu2 = u(gf2,ge,ks)
    qv1 = v(gi,gd1,ks)
    if (yv2) qv2 = v(gi,gd2,ks)
    if (fused) qo = rso(ic,jc,ks)
    !
    do k = ks, ke
      call syncthreads()      ! the previous plane is no longer read
      ss(ti-3,tj-HY) = qs1
      if (xs2) ss(ti-3+TX,tj-HY) = qs2
      if (ys2) ss(ti-3,tj-HY+TY) = qs3
      if (xs2 .and. ys2) ss(ti-3+TX,tj-HY+TY) = qs4
      su(ti-2,tj) = qu1
      if (xu2) su(ti-2+TX,tj) = qu2
      sv(ti,tj-2) = qv1
      if (yv2) sv(ti,tj-2+TY) = qv2
      sm3 = sm2; sm2 = sm1; sm1 = s0; s0 = sp1; sp1 = sp2; sp2 = sp3; sp3 = qn
      wm2 = wm1; wm1 = w0; w0 = wp1; wp1 = qw
      ro = qo
      call syncthreads()
      ! issue the loads of plane k+1 (used in the next pass)
      if (k < ke) then
        qn = s(ic,jc,k+4)
        qw = w(ic,jc,k+2)
        qs1 = s(ga1,gb1,k+1)
        if (xs2) qs2 = s(ga2,gb1,k+1)
        if (ys2) qs3 = s(ga1,gb2,k+1)
        if (xs2 .and. ys2) qs4 = s(ga2,gb2,k+1)
        qu1 = u(gf1,ge,k+1)
        if (xu2) qu2 = u(gf2,ge,k+1)
        qv1 = v(gi,gd1,k+1)
        if (yv2) qv2 = v(gi,gd2,k+1)
        if (fused) qo = rso(ic,jc,k+1)
      end if
      ! ---------------- plane k (as scal_rhs.inc)
      cx = a1*(su(ti,tj)*(s0+ss(ti+1,tj)) - su(ti-1,tj)*(ss(ti-1,tj)+s0)) &
         - a3*(su(ti+1,tj)*(s0+ss(ti+3,tj)) - su(ti-2,tj)*(ss(ti-3,tj)+s0))
      cy = a1*(sv(ti,tj)*(s0+ss(ti,tj+1)) - sv(ti,tj-1)*(ss(ti,tj-1)+s0)) &
         - a3*(sv(ti,tj+1)*(s0+ss(ti,tj+3)) - sv(ti,tj-2)*(ss(ti,tj-3)+s0))
      cz = a1*(w0*(s0+sp1) - wm1*(sm1+s0)) - a3*(wp1*(s0+sp3) - wm2*(sm3+s0))
      vl = vbj; a = 0._rp
      do m = -nbmax, nbmax
        t = sl(m,tj); q = ss(ti,tj+m)
        vl = vl + t*q
        a = a + t*q
      end do
      lap = (l0*s0 + l1*(ss(ti+1,tj)+ss(ti-1,tj)) + l2*(ss(ti+2,tj)+ss(ti-2,tj)) &
             + l3*(ss(ti+3,tj)+ss(ti-3,tj)))*idx2 &
          + (l0*s0 + l1*(sp1+sm1) + l2*(sp2+sm2) + l3*(sp3+sm3))*idz2 + yvis*vl
      uc = b1*(su(ti-1,tj)+su(ti,tj)) - b3*(su(ti-2,tj)+su(ti+1,tj))
      rn = -0.5_rp*(cx*idx + cy/hcj + cz*idz) + kappa*lap + qc + qu*uc
      if (act) then
        if (fused) then
          rs(i,j,k) = s0 + (gdt*rn + zdt*ro + cexp*a + ctot*vbj)
          rso(i,j,k) = rn
        else
          rs(i,j,k) = rn
        end if
      end if
    end do
  end subroutine scal_kernel
  !
  ! launch on the stream of the synchronous OpenACC constructs;
  ! called inside !$acc host_data use_device(u, v, w, s, rs, rso, hc, tab, tabbc)
  subroutine scal_cuf_run(u, v, w, s, rs, rso, hc, tab, tabbc, nxl, ny, nzl, jlo, jhi, kchunk, mode, &
                          idx, idz, idx2, idz2, kappa, qc, qu, vb, vt, yvis, gdt, zdt, cexp, ctot)
    use openacc, only: acc_get_cuda_stream, acc_async_sync
    integer,  intent(in) :: nxl, ny, nzl, jlo, jhi, kchunk, mode
    real(rp), intent(in) :: idx, idz, idx2, idz2, kappa, qc, qu, vb, vt, yvis, gdt, zdt, cexp, ctot
    real(rp), device :: u(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng), v(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    real(rp), device :: w(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng), s(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    real(rp), device :: rs(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng), rso(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    real(rp), device :: hc(jlo:jhi), tab(-nbmax:nbmax, 1:ny), tabbc(2, 1:ny)
    integer(kind=cuda_stream_kind) :: st
    type(dim3) :: grid, tblock
    integer :: kc, ierr
    kc = kchunk; if (kc <= 1) kc = 16
    st = acc_get_cuda_stream(acc_async_sync)
    tblock = dim3(TX, TY, 1)
    grid = dim3((nxl+TX-1)/TX, (ny+TY-1)/TY, (nzl+kc-1)/kc)
    call scal_kernel<<<grid, tblock, 0, st>>>(u, v, w, s, rs, rso, hc, tab, tabbc, nxl, ny, nzl, jlo, jhi, &
      kc, mode, idx, idz, idx2, idz2, kappa, qc, qu, vb, vt, yvis, gdt, zdt, cexp, ctot)
    if (.not. slaunched) then
      slaunched = .true.
      ierr = cudaGetLastError()
      if (ierr /= cudaSuccess) write(*,'(2a)') 'scal_cuf_run: launch failed: ', trim(cudaGetErrorString(ierr))
    end if
  end subroutine scal_cuf_run
#endif
end module mod_cuf
