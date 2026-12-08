! viscous part, pressure gradient and update of the mom_u loop body (cnv = cx+cy+cz)
! --- viscous
vb = lyu_bc(1,j)*uwb + lyu_bc(2,j)*uwt
vl = 0._rp
!$acc loop seq
do m = -nbmax, nbmax
  vl = vl + lyu(m,j)*u(i,j+m,k)
end do
lap = (l0*u(i,j,k) + l1*(u(i+1,j,k)+u(i-1,j,k)) + l2*(u(i+2,j,k)+u(i-2,j,k)) &
       + l3*(u(i+3,j,k)+u(i-3,j,k)))*idx2 &
    + (l0*u(i,j,k) + l1*(u(i,j,k+1)+u(i,j,k-1)) + l2*(u(i,j,k+2)+u(i,j,k-2)) &
       + l3*(u(i,j,k+3)+u(i,j,k-3)))*idz2 + yvis*(vl + vb)
rn = -cnv + nu*lap + fx
if (fused) then
  ru(i,j,k) = u(i,j,k) + gdt*rn + zdt*ruo(i,j,k) + cexp*vl + ctot*vb &
            - pgx*(a1*(p(i+1,j,k)-p(i,j,k)) - a3*(p(i+2,j,k)-p(i-1,j,k)))
  ruo(i,j,k) = rn
else
  ru(i,j,k) = rn
end if
