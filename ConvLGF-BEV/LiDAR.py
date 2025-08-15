import numpy as np
from mayavi import mlab

if __name__ == '__main__':
    bin_file = r"D:\mini\samples\LIDAR_TOP\n008-2018-08-01-15-16-36-0400__LIDAR_TOP__1533151613948222.pcd.bin"
    pointcloud = np.fromfile(bin_file, dtype=np.float32, count=-1).reshape([-1, 4])

    x = pointcloud[:, 0]  # x position of point
    y = pointcloud[:, 1]  # y position of point
    z = pointcloud[:, 2]  # z position of point
    r = pointcloud[:, 3]  # reflectance value of point

    d = np.sqrt(x ** 2 + y ** 2)  # Map Distance from sensor

    vals = 'height'
    if vals == "height":
        col = z
    else:
        col = d
    fig = mlab.figure(bgcolor=(1, 1, 1), size=(200, 200))
    mlab.points3d(x, y, z,
                  d,  # Values used for Color
                  mode="point",
                  colormap='spectral',  # 'bone', 'copper', 'gnuplot', 'spectral', 'summer'
                  # color=(0, 1, 0),   # Used a fixed (r,g,b) instead
                  figure=fig)
    mlab.show()