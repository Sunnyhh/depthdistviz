

def metric_halfspace_anchors(d_mat):

    n=d_mat.shape[0]
    p=np.zeros([n,n])

    for i in range(n):
        for j in range(i,n):
            count_ij = 0
            count_ji = 0
            for k in range(n):
                if d_mat[k,i] <= d_mat[k,j]:
                    count_ij += 1
                if d_mat[k,j] <= d_mat[k,i]: 
                    count_ji += 1
            
            p[i,j] = count_ij / n
            p[j,i] = count_ji / n

    return p

def metric_halfspace_depth(d_mat, p, indexes=None):
    
    n = d_mat.shape[0]
    
    if indexes == None:
        indexes = np.arange(n)
    depth = np.zeros(n)
    
    for k in indexes:
        depth_min = np.inf
        for i in range(n):
            for j in range(i+1, n):
                if d_mat[k,i] <= d_mat[k,j]:
                    depth_min = min(depth_min, p[i,j])
                else:
                    depth_min = min(depth_min, p[j,i])
        depth[k]=depth_min
    
    return depth