! convective part of the mom_v loop body over (i,j,k) of mod_rhs.f90: cx, cy, cz
! --- x: h*u interpolated in y at x-faces i-2, i-1, i, i+1
fm3 = b1*(hc(j)*u(i-2,j,k)+hc(j+1)*u(i-2,j+1,k)) - b3*(hc(j-1)*u(i-2,j-1,k)+hc(j+2)*u(i-2,j+2,k))
fm1 = b1*(hc(j)*u(i-1,j,k)+hc(j+1)*u(i-1,j+1,k)) - b3*(hc(j-1)*u(i-1,j-1,k)+hc(j+2)*u(i-1,j+2,k))
fp1 = b1*(hc(j)*u(i  ,j,k)+hc(j+1)*u(i  ,j+1,k)) - b3*(hc(j-1)*u(i  ,j-1,k)+hc(j+2)*u(i  ,j+2,k))
fp3 = b1*(hc(j)*u(i+1,j,k)+hc(j+1)*u(i+1,j+1,k)) - b3*(hc(j-1)*u(i+1,j-1,k)+hc(j+2)*u(i+1,j+2,k))
cx = a1*(fp1*(v(i,j,k)+v(i+1,j,k)) - fm1*(v(i-1,j,k)+v(i,j,k))) &
   - a3*(fp3*(v(i,j,k)+v(i+3,j,k)) - fm3*(v(i-3,j,k)+v(i,j,k)))
cx = 0.5_rp*cx*idx/hf(j)
! --- y: v interpolated in y at y-centres j-1, j, j+1, j+2
fm3 = b1*(v(i,j-2,k)+v(i,j-1,k)) - b3*(v(i,j-3,k)+v(i,j  ,k))
fm1 = b1*(v(i,j-1,k)+v(i,j  ,k)) - b3*(v(i,j-2,k)+v(i,j+1,k))
fp1 = b1*(v(i,j  ,k)+v(i,j+1,k)) - b3*(v(i,j-1,k)+v(i,j+2,k))
fp3 = b1*(v(i,j+1,k)+v(i,j+2,k)) - b3*(v(i,j  ,k)+v(i,j+3,k))
cy = a1*(fp1*(v(i,j,k)+v(i,j+1,k)) - fm1*(v(i,j-1,k)+v(i,j,k))) &
   - a3*(fp3*(v(i,j,k)+v(i,j+3,k)) - fm3*(v(i,j-3,k)+v(i,j,k)))
cy = 0.5_rp*cy/hf(j)
! --- z: h*w interpolated in y at z-faces k-2, k-1, k, k+1
fm3 = b1*(hc(j)*w(i,j,k-2)+hc(j+1)*w(i,j+1,k-2)) - b3*(hc(j-1)*w(i,j-1,k-2)+hc(j+2)*w(i,j+2,k-2))
fm1 = b1*(hc(j)*w(i,j,k-1)+hc(j+1)*w(i,j+1,k-1)) - b3*(hc(j-1)*w(i,j-1,k-1)+hc(j+2)*w(i,j+2,k-1))
fp1 = b1*(hc(j)*w(i,j,k  )+hc(j+1)*w(i,j+1,k  )) - b3*(hc(j-1)*w(i,j-1,k  )+hc(j+2)*w(i,j+2,k  ))
fp3 = b1*(hc(j)*w(i,j,k+1)+hc(j+1)*w(i,j+1,k+1)) - b3*(hc(j-1)*w(i,j-1,k+1)+hc(j+2)*w(i,j+2,k+1))
cz = a1*(fp1*(v(i,j,k)+v(i,j,k+1)) - fm1*(v(i,j,k-1)+v(i,j,k))) &
   - a3*(fp3*(v(i,j,k)+v(i,j,k+3)) - fm3*(v(i,j,k-3)+v(i,j,k)))
cz = 0.5_rp*cz*idz/hf(j)
