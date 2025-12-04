from scipy import stats
import numpy as np

def run_ab_test_simulation(n_samples=2000):
    print("A/B TESTİ BAŞLATILIYOR: Model A (Mevcut) vs Model B (Yeni)...")
    
    # Simülasyon: Bernoulli Dağılımı (Yazı/Tura mantığı)
    # 1: Hatayı yakaladı, 0: Hatayı kaçırdı
    np.random.seed(42) # Tekrarlanabilirlik için tohum
    
    # Model A: %85 başarı olasılığı ile 2000 test
    results_A = np.random.binomial(n=1, p=0.85, size=n_samples)
    
    # Model B: %87 başarı olasılığı ile 2000 test
    results_B = np.random.binomial(n=1, p=0.87, size=n_samples)
    
    # Ortalamaları hesapla
    mean_A = np.mean(results_A)
    mean_B = np.mean(results_B)
    
    print(f"Model A Başarı Oranı (Recall): %{mean_A*100:.2f}")
    print(f"Model B Başarı Oranı (Recall): %{mean_B*100:.2f}")
    
    # İstatistiksel Test (T-Testi)
    # İki bağımsız grubun ortalamaları arasındaki farkın anlamlı olup olmadığını test eder.
    t_stat, p_value = stats.ttest_ind(results_A, results_B)
    
    print(f"Hesaplanan P-Değeri: {p_value:.5f}")
    
    # Karar Anı
    alpha = 0.05 # %5 Hata payı (Endüstri standardı)
    
    if p_value < alpha:
        print("\nSONUÇ: İstatistiksel olarak ANLAMLI fark var! (H0 reddedildi)")
        print("Mühendislik Kararı: Model B üretime (deployment) alınmalıdır.")
        print(f"Güvenilirlik: %{(1-p_value)*100:.2f}")
    else:
        print("\nSONUÇ: Fark istatistiksel olarak anlamsız. (H0 reddedilemedi)")
        print("Mühendislik Kararı: Model B henüz yeterince kanıtlanamadı. Daha fazla test gerekli.")
        print("Risk Uyarısı: Görülen iyileşme tamamen şans eseri olabilir.")

# Testi çalıştır
if __name__ == "__main__":
    run_ab_test_simulation()