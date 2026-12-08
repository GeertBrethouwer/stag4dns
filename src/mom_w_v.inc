! viscous part, pressure gradient and update of the mom_w loop body (cnv = cx+cy+cz)
! --- viscous (spanwise wall velocity = 0)
vl = 0._rp
!$acc loop seq
do m = -nbmax, nbmax
  vl = vl + lyu(m,j)*w(i,j+m,k)
end do
lap = (l0*w(i,j,k) + l1*(w(i+1,j,k)+w(i-1,j,k)) + l2*(w(i+2,j,k)+w(i-2,j,k)) &
       + l3*(w(i+3,j,k)+w(i-3,j,k)))*idx2 &
    + (l0*w(i,j,k) + l1*(w(i,j,k+1)+w(i,j,k-1)) + l2*(w(i,j,k+2)+w(i,j,k-2)) &
       + l3*(w(i,j,k+3)+w(i,j,k-3)))*idz2 + yvis*vl
rn = -cnv + nu*lap
if (fused) then
  rw(i,j,k) = w(i,j,k) + gdt*rn + zdt*rwo(i,j,k) + cexp*vl &
            - pgz*(a1*(p(i,j,k+1)-p(i,j,k)) - a3*(p(i,j,k+2)-p(i,j,k-1)))
  rwo(i,j,k) = rn
else
  rw(i,j,k) = rn
end if
