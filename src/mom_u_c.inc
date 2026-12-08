! convective part of the mom_u loop body over (i,j,k) of mod_rhs.f90: cx, cy, cz
! --- x: fluxing velocity at x-centres i-1, i, i+1, i+2
fm3 = b1*(u(i-2,j,k)+u(i-1,j,k)) - b3*(u(i-3,j,k)+u(i  ,j,k))
fm1 = b1*(u(i-1,j,k)+u(i  ,j,k)) - b3*(u(i-2,j,k)+u(i+1,j,k))
fp1 = b1*(u(i  ,j,k)+u(i+1,j,k)) - b3*(u(i-1,j,k)+u(i+2,j,k))
fp3 = b1*(u(i+1,j,k)+u(i+2,j,k)) - b3*(u(i  ,j,k)+u(i+3,j,k))
cx = a1*(fp1*(u(i,j,k)+u(i+1,j,k)) - fm1*(u(i-1,j,k)+u(i,j,k))) &
   - a3*(fp3*(u(i,j,k)+u(i+3,j,k)) - fm3*(u(i-3,j,k)+u(i,j,k)))
cx = 0.5_rp*cx*idx
! --- y: v interpolated in x at y-faces j-2, j-1, j, j+1
fm3 = b1*(v(i,j-2,k)+v(i+1,j-2,k)) - b3*(v(i-1,j-2,k)+v(i+2,j-2,k))
fm1 = b1*(v(i,j-1,k)+v(i+1,j-1,k)) - b3*(v(i-1,j-1,k)+v(i+2,j-1,k))
fp1 = b1*(v(i,j  ,k)+v(i+1,j  ,k)) - b3*(v(i-1,j  ,k)+v(i+2,j  ,k))
fp3 = b1*(v(i,j+1,k)+v(i+1,j+1,k)) - b3*(v(i-1,j+1,k)+v(i+2,j+1,k))
cy = a1*(fp1*(u(i,j,k)+u(i,j+1,k)) - fm1*(u(i,j-1,k)+u(i,j,k))) &
   - a3*(fp3*(u(i,j,k)+u(i,j+3,k)) - fm3*(u(i,j-3,k)+u(i,j,k)))
cy = 0.5_rp*cy/hc(j)
! --- z: w interpolated in x at z-faces k-2, k-1, k, k+1
fm3 = b1*(w(i,j,k-2)+w(i+1,j,k-2)) - b3*(w(i-1,j,k-2)+w(i+2,j,k-2))
fm1 = b1*(w(i,j,k-1)+w(i+1,j,k-1)) - b3*(w(i-1,j,k-1)+w(i+2,j,k-1))
fp1 = b1*(w(i,j,k  )+w(i+1,j,k  )) - b3*(w(i-1,j,k  )+w(i+2,j,k  ))
fp3 = b1*(w(i,j,k+1)+w(i+1,j,k+1)) - b3*(w(i-1,j,k+1)+w(i+2,j,k+1))
cz = a1*(fp1*(u(i,j,k)+u(i,j,k+1)) - fm1*(u(i,j,k-1)+u(i,j,k))) &
   - a3*(fp3*(u(i,j,k)+u(i,j,k+3)) - fm3*(u(i,j,k-3)+u(i,j,k)))
cz = 0.5_rp*cz*idz
