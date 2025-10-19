from google.colab import drive
drive.mount('/content/drive')

import pandas as pd
from datetime import date, timedelta, datetime
from numba import njit, types, extending

# CSV dosyasının yolu
file_path = 'file_path'  # change this string according to your path of the necessary CSV files

station_numbers_to_use = [773535, 773422, 760384, 718126, 716241]
"""
relevant_csv_files = ["773535_outlier_filled_std3_20_weeks_dropped.csv",
                      "773422_outlier_filled_std3_20_weeks_dropped.csv",
                      "760384_outlier_filled_std3_20_weeks_dropped.csv",
                      "718126_outlier_filled_std3_20_weeks_dropped.csv",
                      "716241_outlier_filled_std3_20_weeks_dropped.csv"]
"""
csv_file_name_ext = "_outlier_filled_std3_20_weeks_dropped.csv"

# we choose one of the CSV files.
station_num = str(station_numbers_to_use[4])
csv_file_name = station_num + csv_file_name_ext

df = pd.read_csv(file_path+"/"+csv_file_name)

df['timestamp'] = pd.to_datetime(df['timestamp'])

one_week = timedelta(days=7)

test_finish_datetime = datetime(2023,9,21,0,0,0)
test_start_datetime = test_finish_datetime - 12*one_week
val_finish_datetime = test_finish_datetime - 12*one_week
val_start_datetime = test_finish_datetime - 24*one_week
train_finish_datetime = test_start_datetime - 24*one_week
train_start_datetime = test_finish_datetime - 64*one_week

print(test_finish_datetime,test_start_datetime)
print(val_finish_datetime,val_start_datetime)
print(train_finish_datetime,train_start_datetime)

updated_df = df[(df["timestamp"] >= train_start_datetime) & ((df["timestamp"] < test_finish_datetime))]


# -------------------------------------------------------------------------------------
# Fonksiyon: create_train_test_data
# Bu fonksiyon, verilen zaman serisi verilerini (df)
# pencere boyutuna (window_size) göre geciktirir ve
# belirli bir test boyutu (test_size) kadar son veriyi test seti olarak ayırır.
# time_series_col_name parametresi, zaman serisi verisinin bulunduğu sütun adıdır.
# -------------------------------------------------------------------------------------
def create_train_test_data(df, window_size, test_size, time_series_col_name):
    """
    Parametreler:
      df: Zaman serisi verilerini içeren DataFrame.
      window_size: Her örnek için kullanılacak geçmiş veri adedi.
      test_size: Test setinde kullanılacak gün sayısı.
      time_series_col_name: Zaman serisi verisinin bulunduğu sütun adı.

    İşlem:
      1. "timestamp" sütununu datetime formatına çevirir.
      2. Test setini, son test_size kadar gün içeren verilerden oluşturur.
      3. Eğitim setini, geri kalan verilerden oluşturur.
      4. Hem eğitim hem de test seti için pencere yapısı oluşturur.

    Dönüş:
      df_x_train, df_y_train, df_x_test, df_y_test
    """
    # 1. Zaman bilgilerini datetime formatına çeviriyoruz.
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    # 2. Test setinde kaç gün olacağını timedelta ile belirliyoruz.
    days_in_test = timedelta(days=test_size)

    # 3. Test setini son test_size gün içeren veriler olarak ayırıyoruz.
    df_test = df[df["timestamp"] > (df["timestamp"].max() - days_in_test)]
    # 4. Eğitim setini, test setine dahil olmayan veriler olarak ayırıyoruz.
    df_train = df[df["timestamp"] <= (df["timestamp"].max() - days_in_test)]

    # 5. Sadece zaman serisi verilerinin bulunduğu sütunu numpy array olarak alıyoruz.
    df_test_values = df_test[time_series_col_name].values
    df_train_values = df_train[time_series_col_name].values

    # 6. Eğitim ve test verilerini pencere (trajectory) formatına dönüştürüyoruz.
    train_data_as_traj = np.zeros((len(df_train) - window_size, window_size + 1), dtype="float32")
    test_data_as_traj = np.zeros((len(df_test) - window_size, window_size + 1), dtype="float32")

    # Her pencere için, verileri kaydırarak atıyoruz.
    for i in range(window_size + 1):
        train_data_as_traj[:, i] = np.reshape(
            df_train_values[i:len(df_train_values) + i - window_size],
            len(df_train_values[i:i+len(df_train_values)-window_size])
        )
    for i in range(window_size + 1):
        test_data_as_traj[:, i] = np.reshape(
            df_test_values[i:len(df_test_values) + i - window_size],
            len(df_test_values[i:i+len(df_test_values)-window_size])
        )

    # 7. Eğitim verisini özellik (x) ve hedef (y) olarak ayırıyoruz.
    df_x_train = train_data_as_traj[:, :-1]
    df_y_train = train_data_as_traj[:, -1]

    # 8. Test verisini özellik (x) ve hedef (y) olarak ayırıyoruz.
    df_x_test = test_data_as_traj[:, :-1]
    df_y_test = test_data_as_traj[:, -1]

    return df_x_train, df_y_train, df_x_test, df_y_test

# we call the create_train_test_data function to obtain the data.
import warnings

warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Seçmek istediğimiz kolonları listeye ekleyelim
selected_columns = ["timestamp", "total_flow"]

# 2. Hedef sütunu belirleme
time_series_col_name = "total_flow"

window_size = 22 # can change
test_size = 84 # in days # do not change!!!
X_train_val, y_train_val, X_test, y_test = create_train_test_data(updated_df, window_size, test_size, time_series_col_name)

train_val_length = len(X_train_val)
validation_length = int((train_val_length/14)*3)
X_val = X_train_val[train_val_length - validation_length:]
y_val = y_train_val[train_val_length - validation_length:]
X_train = X_train_val[:train_val_length - validation_length]
y_train = y_train_val[:train_val_length - validation_length]

# -------------------------------------------------------------------------------------
# Fonksiyon: euclidean_distance
# Numba'nın @njit dekoratörü ile hızlandırılmış Öklid mesafe hesaplama fonksiyonu.
# -------------------------------------------------------------------------------------
@njit
def euclidean_distance(v1, v2):
    # İki vektör arasındaki Öklid mesafesini hesaplar.
    return np.sqrt(np.sum((v1 - v2) ** 2))

# -------------------------------------------------------------------------------------
# Fonksiyon: weighted_euc_dist
# Ağırlıklı Öklid mesafesi hesaplaması yapar.
# -------------------------------------------------------------------------------------
@njit
def weighted_euc_dist(v1, v2, w):
    # Verilen ağırlıklar (w) ile vektör farkının karesini alıp toplamın karekökünü hesaplar.
    return np.sqrt(np.sum(w * ((v1 - v2) ** 2)))

# -------------------------------------------------------------------------------------
# Fonksiyon: find_nearest_targets
# Bu fonksiyon, eğitim setindeki (df_train_x_values) her bir örnek için,
# test setindeki (df_test_x_values) örneğe en yakın top_k eğitim örneğinin indekslerini bulur.
# Numba'nın extending.overload_method dekoratörü ile yazılmıştır.
# -------------------------------------------------------------------------------------
@extending.overload_method(types.Array, 'shape')
def find_nearest_targets(df_train_x_values, df_test_x_values, top_k):
    """
    Parametreler:
      df_train_x_values: Eğitim setindeki özellik değerleri.
      df_test_x_values: Test setindeki özellik değerleri.
      top_k: Her test örneği için seçilecek en yakın eğitim örneği sayısı.

    İşlem:
      1. Her test örneği için, tüm eğitim örnekleriyle arasındaki ağırlıklı Öklid mesafesini hesaplar.
      2. Bu mesafelerden en küçük top_k mesafeyi veren eğitim örneklerinin indekslerini döner.
    """
    # Eğitim verisinin sütun sayısını belirliyoruz.
    num_cols = df_train_x_values.shape[1]
    length_of_train = int(len(df_train_x_values))

    # Her sütun için ağırlıkları hesaplıyoruz.
    weights = np.array([(2 * (k + 1)) / (num_cols * (num_cols + 1)) for k in range(num_cols)])

    # Sonuçları saklamak için boş bir numpy array oluşturuyoruz.
    nearest_trajectory_indicies_of_train_set = np.zeros((len(df_test_x_values), top_k), dtype=np.float32)

    # Test setindeki her örnek için döngü:
    for i in range(len(df_test_x_values)):
        if i%100 == 0:
          print(i)
        # Tüm eğitim verileri ile olan mesafeleri hesaplamak için boş bir array.
        distances = np.zeros((length_of_train, ), dtype=np.float32)
        # Seçilen test örneği.
        selected_row = df_test_x_values[i]
        # Her bir eğitim örneği için mesafe hesaplaması:
        for j in range(length_of_train):
            row_j = df_train_x_values[j]
            dist = weighted_euc_dist(selected_row, row_j, weights)
            #dist = euclidean_distance(selected_row, row_j)
            distances[j] = dist
        # En küçük top_k mesafeye sahip eğitim örneklerinin indekslerini alıyoruz.
        indicies_of_nearests = np.argpartition(distances, top_k)[:top_k]

        re_distances = distances[indicies_of_nearests]

        # seçilen en yakın top_k tane trajectory de uzaklıklarına göre sıralanıyor ve indeksleri alınıyor.
        #re_distances = np.zeros((top_k, ), dtype=np.float32)
        #for k in range(top_k):
        #    re_dist = weighted_euc_dist(selected_row, df_train_x_values[indicies_of_nearests[k]], weights)
        #    re_distances[k] = re_dist
        dx = np.argsort(re_distances)
        indicies_of_nearests = indicies_of_nearests[dx]

        nearest_trajectory_indicies_of_train_set[i] = indicies_of_nearests

    return nearest_trajectory_indicies_of_train_set

@extending.overload_method(types.Array, 'shape')
def create_B_i(A,M_i):
    S = np.zeros((A,M_i.shape[1]), dtype=np.float32)
    for k in range(M_i.shape[0]):
        B_i_k = np.zeros((A,M_i.shape[1]), dtype=np.float32)
        for j in range(M_i.shape[1]):
            B_i_k[-int(M_i[k,j]):,j] = 1.0

        S += B_i_k
    return S/M_i.shape[0]

@extending.overload_method(types.Array, 'shape')
def resize_block_average(matrix, target_A=100):
    """
    Downsamples a 2D matrix of shape (A, L+1) to shape (target_A, L+1)
    using block averaging along the first dimension (A).

    Parameters
    ----------
    matrix : np.ndarray
        Input array of shape (A, L+1), A can be larger than target_A.
    target_A : int
        Desired number of rows after resizing (default=100).

    Returns
    -------
    reduced : np.ndarray
        Downsampled array of shape (target_A, L+1).
    """
    A, B = matrix.shape   # A = original row count, B = (L+1) column count

    # Compute block size: how many original rows go into one new row
    block_size = A // target_A   # integer division (≈ 1886//100 = 18)

    # Initialize reduced matrix
    reduced = np.zeros((target_A, B), dtype=np.float32)

    # For each new row in reduced matrix
    for i in range(target_A):
        start = i * block_size           # inclusive start index
        end = (i + 1) * block_size       # exclusive end index

        # Compute mean of the block (along axis=0, column-wise)
        # Since numba doesn’t like np.mean(axis=0), we do it manually
        for j in range(B):   # loop over columns
            s = 0.0
            for k in range(start, end):  # sum rows inside the block
                s += matrix[k, j]
            reduced[i, j] = s / block_size  # average

    return reduced

@extending.overload_method(types.Array, 'shape')
def M_matricies_and_BS123_matricies(x_search_set, y_search_set, x_for_set, y_for_set,
                                    top_k, equal_sets, max_value_A, p_val, q_val, m_val):

    # We get the indicies of top_k + 1 nearest windows for each window in x_for_set from x_search_set.
    # The reason for we need +1 is that if the x_search set and x_for_set are equal,
    # we need the ignore the first nearest one which is equal to itself.
    indicies_of_nearests = find_nearest_targets(x_search_set, x_for_set, top_k + 1)

    # we keep window size and x_for_set size in two variables.
    win_size = x_for_set.shape[1]
    x_for_set_size = x_for_set.shape[0]

    # we create the desired output matricies having all entries zero.
    # we fix the number of rows to be 100 as target_max_value_A.
    target_max_value_A = 100

    M_matricies_x_data = np.zeros((len(y_for_set), top_k, win_size + 1), dtype=np.float32)
    BS123_matricies_x_data = np.zeros((len(y_for_set), 4, target_max_value_A, win_size + 1), dtype=np.float32)

    eq_set_par = 0

    if equal_sets == True:
        eq_set_par += 1

    for i in range(x_for_set_size):
        # we take the i-th window in x_for_set.
        the_ith_win = x_for_set[i]

        """
        # we create the augmented i-th window in x_for_set
        the_aug_ith_win = np.zeros((2*win_size-1,), dtype=np.float32)
        for _ in range(win_size-1):
          the_aug_ith_win[2*_+1] = int((the_ith_win[_]+the_ith_win[_+1])/2)
        for _ in range(win_size):
          the_aug_ith_win[2*_] = the_ith_win[_]
        """

        # we obtain nearest trajectories and targets from the search sets.
        for j in range(top_k):
            # we put nearest the j-th nearest window and the target of
            # the j-th nearest window in two variables.
            jth_nearest_win = x_search_set[int(indicies_of_nearests[i][j+eq_set_par])]
            jth_nearest_y = np.array([y_search_set[int(indicies_of_nearests[i][j+eq_set_par])]])

            # we concatenate them to create a row to insert it into the i-th place of M_matricies_x_data.
            concat_y_value = np.concatenate((jth_nearest_win,jth_nearest_y))
            M_matricies_x_data[i, j] = concat_y_value

        # we evaluate the avearage of the all top_k candidates (targets).
        avg_target = np.mean(M_matricies_x_data[i, :, -1])

        S1_matrix = np.zeros((max_value_A, win_size + 1), dtype=np.float32)
        S2_matrix = np.zeros((max_value_A, win_size + 1), dtype=np.float32)
        S3_matrix = np.zeros((max_value_A, win_size + 1), dtype=np.float32)

        for k in range(win_size):
            S1_matrix[:,k] = abs(the_ith_win[k]-p_val)/max_value_A
            S2_matrix[:,k] = abs(the_ith_win[k]-q_val)/max_value_A
            S3_matrix[:,k] = abs(the_ith_win[k]-m_val)/max_value_A

        B_i_matrix = create_B_i(max_value_A, M_matricies_x_data[i])
        S1_matrix[:,-1] = abs(avg_target-p_val)/max_value_A
        S2_matrix[:,-1] = abs(avg_target-q_val)/max_value_A
        S3_matrix[:,-1] = abs(avg_target-m_val)/max_value_A


        BS123_matricies_x_data[i,0] = resize_block_average(B_i_matrix,100)
        BS123_matricies_x_data[i,1] = resize_block_average(S1_matrix,100)
        BS123_matricies_x_data[i,2] = resize_block_average(S2_matrix,100)
        BS123_matricies_x_data[i,3] = resize_block_average(S3_matrix,100)

    return M_matricies_x_data, BS123_matricies_x_data

import numpy as np
import matplotlib.pyplot as plt
from sklearn.mixture import GaussianMixture
from scipy.stats import norm

def estimate_p_q_m(y_values, bins=50, show_plot=True):
    """
    Estimate p, q, m from a bimodal Gaussian Mixture fit and optionally plot.

    Args:
        y_values (array-like): 1D array of values (e.g. y_train).
        bins (int): Number of bins for histogram.
        show_plot (bool): If True, show histogram + GMM fit.

    Returns:
        p, q, m (floats)
    """
    y_values = np.asarray(y_values).reshape(-1, 1)

    # Fit 2-component Gaussian Mixture Model
    gmm = GaussianMixture(n_components=2, random_state=0)
    gmm.fit(y_values)

    # Extract parameters
    means = gmm.means_.flatten()
    stds = np.sqrt(gmm.covariances_).flatten()
    weights = gmm.weights_.flatten()

    # Sort so p < q
    order = np.argsort(means)
    p, q = means[order]
    m = (p + q) / 2

    if show_plot:
        x = np.linspace(y_values.min(), y_values.max(), 1000)
        pdf = np.zeros_like(x)

        # Component PDFs
        for w, mu, sigma in zip(weights, means, stds):
            pdf += w * norm.pdf(x, mu, sigma)
            plt.plot(x, w * norm.pdf(x, mu, sigma), '--', label=f'N({mu:.2f},{sigma:.2f})')

        # Mixture PDF
        plt.plot(x, pdf, 'k-', label='GMM mixture')

        # Histogram
        plt.hist(y_values, bins=bins, density=True, alpha=0.5, color='skyblue', edgecolor='black')

        # Markers
        plt.axvline(p, color='red', linestyle='--', label=f'p1={p:.2f}')
        plt.axvline(q, color='green', linestyle='--', label=f'p2={q:.2f}')
        plt.axvline(m, color='purple', linestyle=':', label=f'p3={m:.2f}')

        plt.legend()
        plt.title("Bimodal Gaussian Mixture Fit")
        plt.xlabel("Value")
        plt.ylabel("Density")
        plt.savefig("bimodal_dist_716241.png")
        plt.show()

    return float(p), float(q), float(m)

# estimate_p_q_m için testler

p, q, m = estimate_p_q_m(y_train_val, bins=20, show_plot=True)

top_k = 30 #can change

# we define the file path to save processed data.
file_path_to_save = 'file_path_to_save' # change according to the path at which you wish to save the processed data.

proc_M_x_train, proc_BS_x_train = M_matricies_and_BS123_matricies(X_train_val,y_train_val,X_train_val,y_train_val,top_k,True,max_flow_value,p,q,m)
np.save(file_path_to_save+'proc_M_x_train_top_k_30_W_22_station_' + station_num + '.npy', proc_M_x_train)
np.save(file_path_to_save+'proc_BS_x_train_top_k_30_W_22_station_'+ station_num + '.npy', proc_BS_x_train)


proc_M_x_test, proc_BS_x_test  = M_matricies_and_BS123_matricies(X_train_val,y_train_val,X_test,y_test,top_k,False,max_flow_value,p,q,m)

np.save(file_path_to_save+'proc_M_x_test_top_k_30_W_22_station_' + station_num + '.npy', proc_M_x_test)
np.save(file_path_to_save+'proc_BS_x_test_top_k_30_W_22_station_' + station_num + '.npy', proc_BS_x_test)
np.save(file_path_to_save+'y_train_top_k_30_W_22_station_' + station_num + '.npy', y_train_val)
np.save(file_path_to_save+'y_test_top_k_30_W_22_station_' + station_num + '.npy', y_test)


