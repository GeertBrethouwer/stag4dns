! div_kernel and corr_kernel of mod_cuf.F90 (proj_cuf), included once per tile height KTY with the
! launch bound KLB and the kernel names DIVK, CORRK set by the preprocessor (no quotes in this file:
! it goes through the C preprocessor)
  attributes(global) launch_bounds(KLB) subroutine DIVK(u, v, w, d, dvt, nxl, ny, nzl, jlo, jhi, kc, &
      idx, idz, fac)
    integer,  value :: nxl, ny, nzl, jlo, jhi, kc
    real(rp), value :: idx, idz, fac
    real(rp), device, intent(in)  :: u(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    real(rp), device, intent(in)  :: v(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    real(rp), device, intent(in)  :: w(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    real(rp), device, intent(out) :: d(nxl, ny, nzl)
    real(rp), device, intent(in)  :: dvt(-nbmax:nbmax, 1:ny)
    real(rp), shared :: su(-1:TX+1, 1:KTY), sv(1:TX, 1-HY:KTY+HY), sl(-nbmax:nbmax, 1:KTY)
    integer  :: ti, tj, i0, j0, i, j, ic, jc, k, ks, ke, m, gf1, gf2, ge, gi, gd1, gd2
    logical  :: act, xu2, yv2
    real(rp) :: qu1, qu2, qv1, qv2, qw, wm2, wm1, w0, wp1, s
    ti = threadIdx%x; tj = threadIdx%y
    i0 = (blockIdx%x-1)*TX; j0 = (blockIdx%y-1)*KTY
    i = i0+ti; j = j0+tj
    ks = (blockIdx%z-1)*kc + 1; ke = min(ks+kc-1, nzl)
    act = (i <= nxl .and. j <= ny)
    ic = min(i, nxl); jc = min(j, ny)
    ! tile entries of this thread: su (ti-2, tj) [+TX if xu2], sv (ti, tj-HY) [+KTY if yv2]
    xu2 = (ti-2+TX <= TX+1); yv2 = (tj-HY+KTY <= KTY+HY)
    gf1 = min(i0+ti-2, nxl+ng); gf2 = min(i0+ti-2+TX, nxl+ng); ge = min(j0+tj, jhi)
    gi  = min(i0+ti, nxl+ng);   gd1 = min(j0+tj-HY, jhi);      gd2 = min(j0+tj-HY+KTY, jhi)
    qu2 = 0; qv2 = 0
    if (ti <= 2*nbmax+1) sl(ti-1-nbmax, tj) = dvt(ti-1-nbmax, jc)
    wm2 = 0
    wm1 = w(ic,jc,ks-2); w0 = w(ic,jc,ks-1); wp1 = w(ic,jc,ks)
    qw = w(ic,jc,ks+1)
    qu1 = u(gf1,ge,ks)
    if (xu2) qu2 = u(gf2,ge,ks)
    qv1 = v(gi,gd1,ks)
    if (yv2) qv2 = v(gi,gd2,ks)
    do k = ks, ke
      call syncthreads()
      su(ti-2,tj) = qu1
      if (xu2) su(ti-2+TX,tj) = qu2
      sv(ti,tj-HY) = qv1
      if (yv2) sv(ti,tj-HY+KTY) = qv2
      wm2 = wm1; wm1 = w0; w0 = wp1; wp1 = qw
      call syncthreads()
      if (k < ke) then
        qw = w(ic,jc,k+2)
        qu1 = u(gf1,ge,k+1)
        if (xu2) qu2 = u(gf2,ge,k+1)
        qv1 = v(gi,gd1,k+1)
        if (yv2) qv2 = v(gi,gd2,k+1)
      end if
      ! as divergence (mod_rhs)
      s = (a1*(su(ti,tj)-su(ti-1,tj)) - a3*(su(ti+1,tj)-su(ti-2,tj)))*idx &
        + (a1*(w0-wm1) - a3*(wp1-wm2))*idz
      do m = -nbmax, nbmax
        s = s + sl(m,tj)*sv(ti,tj+m)
      end do
      if (act) d(i,j,k) = s*fac
    end do
  end subroutine DIVK
  !
  attributes(global) launch_bounds(KLB) subroutine CORRK(u, v, w, p, ph, py, gpt, nxl, ny, nzl, &
      jlo, jhi, kc, fx, fz, fac, sh)
    integer,  value :: nxl, ny, nzl, jlo, jhi, kc
    real(rp), value :: fx, fz, fac, sh
    real(rp), device, intent(inout) :: u(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    real(rp), device, intent(inout) :: v(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    real(rp), device, intent(inout) :: w(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    real(rp), device, intent(inout) :: p(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    real(rp), device, intent(in)    :: ph(1-ng:nxl+ng, jlo:jhi, 1-ng:nzl+ng)
    real(rp), device, intent(in)    :: py(nxl, ny, nzl), gpt(-nbmax:nbmax, 0:ny)
    real(rp), shared :: sf(0:TX+2, 1-HY:KTY+HY), sg(-nbmax:nbmax, 1:KTY)
    integer  :: ti, tj, i0, j0, i, j, ic, jc, k, ks, ke, m, gx1, gx2, gy1, gy2
    logical  :: act, x2, y2
    real(rp) :: q1, q2, q3, q4, qf, qu, qv, qw, qp, qy, fm1, f0, fp1, fp2, s, uu, vv, ww, pp, yy
    ti = threadIdx%x; tj = threadIdx%y
    i0 = (blockIdx%x-1)*TX; j0 = (blockIdx%y-1)*KTY
    i = i0+ti; j = j0+tj
    ks = (blockIdx%z-1)*kc + 1; ke = min(ks+kc-1, nzl)
    act = (i <= nxl .and. j <= ny)
    ic = min(i, nxl); jc = min(j, ny)
    ! tile entries of this thread: sf (ti-1, tj-HY) [+TX if x2] x [+KTY if y2]
    x2 = (ti-1+TX <= TX+2); y2 = (tj-HY+KTY <= KTY+HY)
    gx1 = min(i0+ti-1, nxl+ng); gx2 = min(i0+ti-1+TX, nxl+ng)
    gy1 = min(j0+tj-HY, jhi);   gy2 = min(j0+tj-HY+KTY, jhi)
    q2 = 0; q3 = 0; q4 = 0
    if (ti <= 2*nbmax+1) sg(ti-1-nbmax, tj) = gpt(ti-1-nbmax, jc)
    ! phi(k-1..k+2) of the column: before plane ks phi(ks-1..ks+1), load of phi(ks+2)
    fm1 = 0
    f0  = phiv(py, ph, ic, jc, ks-1, nxl, ny, nzl, jlo, jhi)
    fp1 = phiv(py, ph, ic, jc, ks,   nxl, ny, nzl, jlo, jhi)
    fp2 = phiv(py, ph, ic, jc, ks+1, nxl, ny, nzl, jlo, jhi)
    qf  = phiv(py, ph, ic, jc, ks+2, nxl, ny, nzl, jlo, jhi)
    q1 = phiv(py, ph, gx1, gy1, ks, nxl, ny, nzl, jlo, jhi)
    if (x2) q2 = phiv(py, ph, gx2, gy1, ks, nxl, ny, nzl, jlo, jhi)
    if (y2) q3 = phiv(py, ph, gx1, gy2, ks, nxl, ny, nzl, jlo, jhi)
    if (x2 .and. y2) q4 = phiv(py, ph, gx2, gy2, ks, nxl, ny, nzl, jlo, jhi)
    qu = u(ic,jc,ks); qv = v(ic,jc,ks); qw = w(ic,jc,ks); qp = p(ic,jc,ks); qy = py(ic,jc,ks)
    do k = ks, ke
      call syncthreads()
      sf(ti-1,tj-HY) = q1
      if (x2) sf(ti-1+TX,tj-HY) = q2
      if (y2) sf(ti-1,tj-HY+KTY) = q3
      if (x2 .and. y2) sf(ti-1+TX,tj-HY+KTY) = q4
      fm1 = f0; f0 = fp1; fp1 = fp2; fp2 = qf
      uu = qu; vv = qv; ww = qw; pp = qp; yy = qy
      call syncthreads()
      ! issue the loads of plane k+1 (used in the next pass)
      if (k < ke) then
        qf = phiv(py, ph, ic, jc, k+3, nxl, ny, nzl, jlo, jhi)
        q1 = phiv(py, ph, gx1, gy1, k+1, nxl, ny, nzl, jlo, jhi)
        if (x2) q2 = phiv(py, ph, gx2, gy1, k+1, nxl, ny, nzl, jlo, jhi)
        if (y2) q3 = phiv(py, ph, gx1, gy2, k+1, nxl, ny, nzl, jlo, jhi)
        if (x2 .and. y2) q4 = phiv(py, ph, gx2, gy2, k+1, nxl, ny, nzl, jlo, jhi)
        qu = u(ic,jc,k+1); qv = v(ic,jc,k+1); qw = w(ic,jc,k+1); qp = p(ic,jc,k+1); qy = py(ic,jc,k+1)
      end if
      ! as correct_vel (mod_rhs) and the update of p in project_incremental
      if (act) then
        u(i,j,k) = (uu - fx*(a1*(sf(ti+1,tj)-sf(ti,tj)) - a3*(sf(ti+2,tj)-sf(ti-1,tj)))) + sh
        w(i,j,k) = ww - fz*(a1*(fp1-f0) - a3*(fp2-fm1))
        if (j < ny) then
          s = 0._rp
          do m = -nbmax, nbmax
            s = s + sg(m,tj)*sf(ti,tj+m)
          end do
          v(i,j,k) = vv - fac*s
        end if
        p(i,j,k) = pp + yy
      end if
    end do
  end subroutine CORRK
