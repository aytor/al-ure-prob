import tensorflow as tf

from trieste.space import Box
from trieste.data import Dataset

class Sampler:

    def __init__(
        self, f, iobs, tobs, x_lim, y_lim, z_lim):
        self.ocp = f
        # self.cov = cov_eci # eci frame

        # lower and upper bounds on dx,dy,dz on the ECI frame
        self.l = [-x_lim, -y_lim, -z_lim]
        self.u = [x_lim, y_lim, z_lim]

        self.search_space = Box(self.l, self.u)

        self.iter = 0
        self.active_iter = tobs
        self.num_initial_points = iobs
        self.initial_query_points = self.search_space.sample(self.num_initial_points)
        self.initial_data = self.observer(self.initial_query_points)


    def observer(self, query_points: tf.Tensor):
        """
        query_points: shape (N, 3)
        returns Dataset(x, y) where y = Q(dx)
        """
        X = query_points.numpy()
        Y = []

        for dx in X:
            self.iter += 1
            Q, _, _, _ = self.ocp(dx)
            print(
                f"  iter: [{self.iter}/{self.active_iter+self.num_initial_points}]",
                end=' '
            )
            # print(f"{dx}", end=' -> ')
            print(f"Q(x)={Q}", end="\n")
            Y.append([float(Q)])  # dim must be (N,1)

        return Dataset(query_points, tf.convert_to_tensor(Y, dtype=tf.float64))
