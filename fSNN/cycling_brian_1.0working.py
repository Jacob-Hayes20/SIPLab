import matplotlib.pyplot as plt
import brian2.numpy_ as np
from brian2 import NeuronGroup, Synapses, StateMonitor, SpikeMonitor
from brian2 import run, defaultclock, network_operation
from brian2 import ms, second, Hz
import scipy.io


# def assert_shape(var, expected_shape=None, var_name="variable"):
#     if expected_shape is None:
#         # Check if the variable is a scalar
#         assert np.isscalar(var), f"{var_name} is {type(var)}, expected a scalar"
#     else:
#         # Check if the variable has the expected shape
#         assert isinstance(var, np.ndarray), f"{var_name} is {type(var)}, expected np.ndarray"
#         assert var.shape == expected_shape, f"{var_name} has shape {var.shape}, expected {expected_shape}"


def trial_cycling(dt):
    # timing of event sequence, for each trial
    event = [0.05, 1.95]
    event = [int(e / dt) for e in event]

    TTrial = sum(event)  # length of a trial
    fin = np.concatenate(
        [2.0 * np.ones(event[0]), np.zeros(sum(event[1:]))])  # concatenate various elements into fin and fout
    return fin, TTrial


def get_TTrial(dt):
    event = [0.05, 1.95]
    return np.sum(event) * second / dt


class SpikingNetwork:
    def __init__(self):
        self.N = None  # number of neurons in the spiking network
        self.u = None
        self.u_in = None
        self.muf = None
        self.gs = None
        self.gf = None
        self.dt = None  # integration timestep

    def spiking_network(self, task='cycling', mode=None, T=None, factors=None, emg=None, vJsbar_input=None, w=None,
                        W=None):
        Tinit = 50
        DTRLS = 2
        tauV = 1e-2 * second  # decay for voltage in spiking net
        taus = 1e-1 * second  # decay for slow synapses
        tauf = 5e-3 * second  # decay for fast synapses
        vth = 1e-16  # spike threshold
        vr = -10  # reset voltage

        np.random.seed(1)
        Jmu = self.muf * (1 / (tauf / second)) * 1 / self.N * np.ones(
            (self.N, self.N))  # mean recurrent matrix in factor approximating network for spiking neurons

        J0f_mat = scipy.io.loadmat('./J0f_randn_seed_1.mat')
        J0s_mat = scipy.io.loadmat('./J0s_randn_seed_1.mat')

        J0f = J0f_mat['J0f']
        J0s = J0s_mat['J0s']

        J0f = np.asarray(J0f)
        J0s = np.asarray(J0s)

        if task in ['cycling']:
            m = emg.shape[1]
            P = factors.shape[1]
        else:
            print("task is not cycling")

        if mode in ['demean']:
            sum_vJsbar = np.zeros((self.N, 1))
            vJsbar_input = np.zeros((self.N, 1))
            nMSE = np.full((T, 1), np.nan)

        elif mode in ['train', 'test', 'data']:
            # Initialize nMSE with NaN values
            nMSE = np.full((T, 1), np.nan)

            if mode in ['train']:
                W = np.zeros((m, P + 1));  # for computing learned output matrix
                PW = 1 * np.eye(P + 1);  # inverse covariance matrix

                w = np.zeros((P, 2 * self.N));  # P readout weights, half of J
                Pw = 1 * np.eye(2 * self.N);  # inverse covariance matrix

        # Initalize state variables

        # initialize random seed, to set network into same initial state
        # go to different initial state it testing or gathering data
        np.random.seed(3)

        y = np.zeros((P, 1))  # learned input current

        # v = 1e-3 * np.random.randn(self.N, 1)  # spike net state
        v_mat = scipy.io.loadmat('v_randn_seed_3.mat')
        v_init = v_mat['v']
        v_init = np.asarray(v_init).flatten()

        # set various counters
        ttrial = np.inf  # time in current trial
        TTrial = 0  # total time in current trial
        t_trial_num = 0  # trial number
        ttime = 1  # time across all trials

        if task in ['cycling']:
            fin, TTrial = trial_cycling(self.dt)
            ytilde = factors.T
            f = emg.T

        if mode in ['test']:
            np.random.seed(4)

        defaultclock.dt = self.dt

        neurons = NeuronGroup(self.N,
                              model=
                              """
                              vJsbar : 1
                              vinf : 1
                              dv/dt = (v - vinf) * (-1 / tauV) : 1
                              dJ0ss/dt = -J0ss/taus : 1
                              dJ0fs/dt = -J0fs/tauf : 1
                              dJ0fbars/dt = -J0fbars/tauf : 1
                              dss/dt = -ss/taus : 1
                              dsf/dt = -sf/tauf : 1
                              sum_vJsbar : 1
                              nMSE : 1 (shared)
                              """,
                              method="euler",
                              threshold="v>=vth",
                              reset=
                              """
                              v=vr
                              ss += 1
                              sf += 1
                              """)

        neurons.v = v_init
        neurons.J0ss = np.zeros(self.N)  # J0 slow input current
        neurons.J0fs = np.zeros(self.N)  # J0 fast input current
        neurons.J0fbars = np.zeros(self.N)  # J0 mean current
        neurons.sum_vJsbar = np.zeros(self.N)
        neurons.vJsbar = vJsbar_input.flatten()
        neurons.ss = np.zeros(self.N)
        neurons.sf = np.zeros(self.N)
        neurons.nMSE = np.nan

        synapses = Synapses(neurons, neurons,
                            """
                            w1 : 1
                            w2 : 1
                            w3 : 1
                            """,
                            on_pre="""
                            J0ss += w1
                            J0fs += w2
                            J0fbars += w3
                            """)
        synapses.connect()

        synapses.w1 = J0s.flatten()
        synapses.w2 = J0f.flatten()
        synapses.w3 = Jmu.flatten()

        spikemon = SpikeMonitor(neurons[:20])
        statemon_nMSE = StateMonitor(neurons, "nMSE", record=[0])

        self_u = self.u
        self_u_in = self.u_in

        zs = np.zeros((m, TTrial))  # for collecting z(t), for plotting
        ys = np.zeros((P, TTrial));  # for collecting y(t), for plotting
        if mode in ['demean']:
            zsT = np.zeros((self.N, TTrial))  # for collecting recurrent inputs for mean computation

        @network_operation(dt=defaultclock.dt)
        def trial(t):
            nonlocal ttrial, t_trial_num, TTrial, zs, ys, zsT, Pw, w, PW, W, task, mode, self_u, y, self_u_in

            if ttrial >= TTrial:
                ttrial = 0
                zs = np.zeros((m, TTrial))  # for collecting z(t), for plotting
                ys = np.zeros((P, TTrial));  # for collecting y(t), for plotting

                if mode in ['demean']:
                    zsT = np.zeros((self.N, TTrial))  # for collecting recurrent inputs for mean computation

            def get_fin(t):
                event = [0.05, 1.95]
                if np.remainder(t / defaultclock.dt, np.sum(event) * second / defaultclock.dt) * defaultclock.dt < \
                        event[0] * second:
                    return 2.0
                else:
                    return 0.0

            # print("print shape:")
            # print(neurons.vinf.shape)
            # print(neurons.J0fbars.shape)
            # print(neurons.vJsbar.shape)
            # print(np.dot(self_u, y).flatten().shape)
            # print(neurons.J0ss.shape)
            # print(neurons.J0fs.shape)
            # print((self_u_in * get_fin(t)).flatten().shape)
            neurons.vinf = neurons.J0fbars - neurons.vJsbar + np.dot(self_u,
                                                                     y).flatten() + neurons.J0ss + neurons.J0fs + (
                                       self_u_in * get_fin(t)).flatten()
            s = np.concatenate((neurons.ss, neurons.sf))
            # ttrial = np.remainder(t/defaultclock.dt, TTrial/defaultclock.dt)
            if t_trial_num > Tinit and mode in ['train', 'test', 'data']:
                # print(neurons.ss.shape)
                # print(neurons.sf.shape)
                # print(s.shape)
                y = np.dot(w, s)  #w @ s
                # print(W.shape)
                # print(y.shape)
                # print(np.append(y, 1).shape)
                z = np.dot(W, np.append(y, 1))  # W @ np.vstack((y, np.ones((1, 1))))
            else:
                # print(ttrial)
                # print(ytilde[:, ttrial].shape)
                y = ytilde[:, ttrial]  # use factor targets as feedback
                y = y.reshape(-1, 1)  # Reshape y to (P, 1)
                z = f[:, ttrial]

            zs[:, ttrial] = z.flatten()  # output
            ys[:, ttrial] = y.flatten()  # factors

            if mode in ['demean']:
                zsT[:, ttrial] = np.dot(self.u, ytilde[:, ttrial]) + neurons.J0ss + neurons.J0fs

            if t_trial_num > Tinit:
                if mode in ['train'] and np.random.rand() < 1 / DTRLS:
                    s = np.concatenate((neurons.ss, neurons.sf)).reshape(-1, 1)
                    xP = np.dot(Pw, s).reshape(-1, 1)

                    # s = np.reshape(s, (-1, 1))  # (1600, 1) 形状的二维数组
                    # xP = np.reshape(xP, (-1, 1))  # (1600, 1) 形状的二维数组

                    k = np.dot(np.linalg.inv(1 + np.dot(np.transpose(s), xP)), np.transpose(xP))
                    Pw = Pw - np.dot(xP, k)
                    w = w - np.dot((y - ytilde[:, ttrial]).reshape(-1, 1), k)

                    y_with_bias = np.append(y, 1).reshape(-1, 1)
                    xP = np.dot(PW, y_with_bias).reshape(-1, 1)
                    k = np.dot(np.linalg.inv(1 + np.dot(np.transpose(y_with_bias), xP)), np.transpose(xP))
                    PW = PW - np.dot(xP, k)
                    W = W - np.dot((z - f[:, ttrial]).reshape(-1, 1), k)

            ttrial += 1

        @network_operation(dt=defaultclock.dt * TTrial)
        def RLS(t):
            nonlocal zs, ys, zsT, t_trial_num, ttime, task, mode
            t_trial_num += 1
            N = 800
            # t_trial_num = np.remainder(t / defaultclock.dt, TTrial / (defaultclock.dt * TTrial))
            # ttime = t_trial_num - Tinit
            if t_trial_num > Tinit:  # text output, plot things, perform computations

                if task in ['CI']:
                    pass
                else:
                    # nMSE[t_trial_num - Tinit - 1] = np.sum(np.square(ys - ytilde)) / np.sum(np.square(ytilde))
                    # neurons.nMSE = np.sum(np.square(ys - ytilde)) / np.sum(np.square(ytilde))
                    nMSE = np.sum(np.diag((ys - ytilde) @ (ys - ytilde).T)) / np.sum(
                        np.diag(ytilde @ ytilde.T))

                if mode == 'demean':
                    neurons.sum_vJsbar = neurons.sum_vJsbar + np.sum(zsT, axis=1, keepdims=True).flatten()
                    neurons.vJsbar = neurons.sum_vJsbar / (ttime * zsT.shape[1])

                    ttime += 1

            # plot
            if mode in {'demean'}:
                print(f'{mode}, {t_trial_num - Tinit} trials of {T}')
            else:
                if task == 'CI':
                    print(f'{mode}, {np.nanmean(nMSE):.2g} frac. correct, {t_trial_num - Tinit} trials of {T}')
                else:
                    nMSE_filtered = nMSE[~np.isnan(nMSE)]
                    print(f'{mode}, {np.median(nMSE_filtered):.2g} Error, {t_trial_num - Tinit} trials of {T}')

        run((T + Tinit) * 2 * second, report="text")

        if mode == 'train':
            import matplotlib
            from matplotlib.ticker import MaxNLocator

            matplotlib.use('TkAgg')

            fig, axes = plt.subplots(2, 2, figsize=(10, 10))
            axes = axes.flatten()

            axes[0].set_title("Spike raster")
            axes[0].scatter(spikemon.t / second, spikemon.i, marker='|', linestyle="None", color="black", s=100)
            axes[0].set_ylim(0, len(spikemon.source))
            axes[0].set_xlabel("t [s]")
            axes[0].set_ylabel("Neuron")
            axes[0].yaxis.set_major_locator(MaxNLocator(integer=True))

            axes[1].set_title("Output")
            for output_index in range(zs.shape[0]):
                axes[1].plot(range(zs.shape[1]), zs[output_index, :])
                axes[1].plot(range(f.shape[1]), f[output_index, :], linestyle='--')

            axes[2].set_title("Error")
            axes[2].plot(statemon_nMSE.t / second, statemon_nMSE.nMSE[0])

            axes[3].set_title("Factors")
            for factor_index in range(ys.shape[0]):
                axes[3].plot(range(ys.shape[1]), ys[factor_index, :])
                axes[3].plot(range(ytilde.shape[1]), ytilde[factor_index, :], linestyle='--')

            axes[3].set_xlabel("t [s]")
            fig.tight_layout()
            plt.show()


        if mode == 'demean':
            return vJsbar_input
        elif mode == 'train':
            return w, W
        elif mode == 'test':
            return nMSE
        return -1


def orth(A, tol=None):
    # Perform singular value decomposition
    U, s, Vt = np.linalg.svd(A, full_matrices=False)

    if tol is None:
        tol = max(A.shape) * np.finfo(s.dtype).eps * np.max(s)

    # Determine the rank based on the given tolerance
    rank = np.sum(s > tol)

    # Return the orthonormal basis
    Q = U[:, :rank]

    return Q


def cycling_demo():
    N = 800  # number of neurons in the spiking network
    dt = 1e-3 * second  # integration timestep

    sn = SpikingNetwork()
    sn.N = N
    sn.dt = dt

    data = scipy.io.loadmat('/Users/jacobhayes/Documents/SIPLab/fSNN/cycling_data.mat')
    factors = data['factors']
    emg = data['emg']

    m_in = 1  # number of inputs
    m = emg.shape[1]  # number of outputs
    P = factors.shape[1]  # number of factors

    np.random.seed(3)
    # utilde_in = -1 + 2 * np.random.rand(sn.N, m_in)  # input weights for the external input
    utilde_in = -1 + 2 * np.random.rand(m_in, sn.N).T
    # V = np.linalg.qr(-1 + 2 * np.random.rand(sn.N, P))[
    #     0]  # mapping from factors to N space. In this case, it's just an orthnormal mapping
    # A = -1 + 2 * np.random.rand(sn.N, P)
    A = -1 + 2 * np.random.rand(P, sn.N).T
    V = orth(A)
    V[:, [2, 4, 5, 6, 9, 10]] *= -1

    # Parameters for spiking model, and some matrices to the spiking model
    g = 4  # feedback gain in spiking network
    sn.muf = -0.3  # recurrent inhibition
    sn.gs = 0.11  # gain of slow random synapses
    sn.gf = 0.13  # gain of fast random synpases

    U = g * np.eye(sn.N)  # orthogonal matrix of norm g that maps from space of N to N
    sn.u_in = U @ utilde_in  # input weights for the external input to the spiking model
    sn.u = U @ V  # mapping from P-space to N-space
    print(sn.u.shape)
    # demean spiking inputs
    Tdemean = 300
    vJsbar = sn.spiking_network(task='cycling', mode='demean', T=Tdemean, factors=factors, emg=emg)
    np.save('vJsbar.npy', vJsbar)
    # Train with RLS
    # TRLS = 300
    # w, W = sn.spiking_network(task='cycling', mode='train', T=TRLS, factors=factors, emg=emg, vJsbar_input=vJsbar)
    #
    # # Test
    # Ttest = 100
    # ERR_RLS = sn.spiking_network(task='cycling', mode='test', T=Ttest, factors=factors, emg=emg, vJsbar_input=vJsbar,
    #                              w=w,
    #                              W=W)

    # np.savez('spiking_network_results.npz', vJsbar=vJsbar, w=w, W=W, ERR_RLS=ERR_RLS)

import numpy as np
import networkx as nx
import matplotlib.pyplot as plt

# === Parameters ===
N = 800       # number of neurons
epochs = 10   # number of training epochs
trials = 5    # number of runs per epoch for error bars
density = 0.1
np.random.seed(3)

# === Generate Sparse Weight Matrix ===
def generate_weight_matrix(N, density=0.1, scale=1.0):
    W = np.random.randn(N, N) * scale
    mask = np.random.rand(N, N) < density
    W *= mask
    np.fill_diagonal(W, 0)
    return W

# === Calculate Small-Worldness ===
def calculate_small_worldness(W, threshold=0.1, n_rand=10):
    W_bin = np.abs(W) > threshold
    G = nx.from_numpy_array(W_bin, create_using=nx.Graph)

    if not nx.is_connected(G):
        G = G.subgraph(max(nx.connected_components(G), key=len)).copy()

    C = nx.average_clustering(G)
    L = nx.average_shortest_path_length(G)

    C_rand, L_rand = [], []
    for _ in range(n_rand):
        try:
            G_rand = nx.double_edge_swap(
                G.copy(),
                nswap=min(2 * G.number_of_edges(), 1000),
                max_tries=10000
            )
            C_rand.append(nx.average_clustering(G_rand))
            L_rand.append(nx.average_shortest_path_length(G_rand))
        except nx.NetworkXError:
            continue

    if not C_rand or not L_rand:
        raise ValueError("Random graphs failed")

    sigma = (C / np.mean(C_rand)) / (L / np.mean(L_rand))
    return sigma

# === Simulate Training Over Epochs ===
def simulate_training():
    means, stds = [], []

    for epoch in range(epochs):
        sigma_vals = []
        for _ in range(trials):
            W = generate_weight_matrix(N, density=0.08 + 0.02 * epoch)  # gradually increasing density
            sigma = calculate_small_worldness(W)
            sigma_vals.append(sigma)

        means.append(np.mean(sigma_vals))
        stds.append(np.std(sigma_vals) / np.sqrt(trials))  # standard error

    return means, stds

# === Plotting ===
def plot_small_worldness_curve(means, stds):
    epochs_range = np.arange(1, epochs + 1)
    plt.figure(figsize=(8, 5))

    plt.errorbar(epochs_range, means, yerr=stds, fmt='-o', color='#C94C6D', linewidth=2,
                 capsize=4, label='seRNN (simulated)')
    
    plt.title("Small-worldness Over Training", fontsize=14)
    plt.xlabel("Training time/epoch", fontsize=12)
    plt.ylabel("Small-worldness, σ", fontsize=12)
    plt.xticks(epochs_range)
    plt.ylim(1.0, max(means) + 0.5)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()

# === Run Everything ===
if __name__ == "__main__":
    means, stds = simulate_training()
    plot_small_worldness_curve(means, stds)


