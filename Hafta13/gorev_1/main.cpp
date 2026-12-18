// Görev 1 - ROI'de elde edilen renk histogramını bir öznitelik vektörü haline getirme.
//
// Yapılanlar:
//   1. kahve.png'de fincanı içeren bir ROI seçilir (komut satırından değiştirilebilir).
//   2. ROI'nin renk histogramı üç farklı şekilde, döngüyle elle sayılarak
//      vektöre çevrilir (ortak/vektor_ortak.hpp):
//        a) marjinal BGR : her kanal ayrı, 3 x n boyut
//        b) ortak 3B BGR : (b, g, r) hücreleri, n^3 boyut
//        c) HSV H-S      : ton x doygunluk, parlaklık (V) kullanılmaz
//      Vektörler L1 normalize edilir (toplam = 1), böylece farklı boyuttaki
//      ROI'ler karşılaştırılabilir.
//   3. Doğrulama: aynı vektörler cv::calcHist ile hesaplanır, en büyük fark
//      ve süre raporlanır.
//   4. Parametre analizi:
//        - sele sayısı (4..64): vektör boyutu, süre, ayırt edicilik (AUC)
//        - renk uzayı: parlaklık değişimine dayanıklılık
//        - ROI boyutu: L1 normalizasyonunun etkisi
//
// Çalıştırma (Hafta13 klasöründen):
//   ./gorev_1/gorev_1 [veri] [sonuclar] [x y w h]
//
// Çıktılar: sonuclar/g1_*.png, g1_*.csv, g1_rapor.txt
#include "../ortak/vektor_ortak.hpp"

using namespace ov;

namespace {

// ROI'yi ve etiketini görüntü üzerine çizer
cv::Mat roiCiz(const cv::Mat& img, const cv::Rect& r, const std::string& etiket) {
    cv::Mat c = img.clone();
    cv::rectangle(c, r, {0, 255, 255}, 2);
    cv::putText(c, etiket, {r.x + 4, r.y + 20}, cv::FONT_HERSHEY_SIMPLEX, 0.6, {0, 255, 255}, 2, cv::LINE_AA);
    return c;
}

// HS histogramını (H satır, S sütun) ısı haritası olarak çizer
cv::Mat hsIsiHaritasi(const Vektor& v, int hSele, int sSele, int olcek = 14) {
    cv::Mat m(hSele, sSele, CV_32F);
    for (int h = 0; h < hSele; ++h)
        for (int s = 0; s < sSele; ++s) m.at<float>(h, s) = static_cast<float>(v[static_cast<size_t>(h) * sSele + s]);
    // Küçük değerler de görünsün diye karekök ölçeği
    cv::sqrt(m, m);
    cv::Mat u8, renk;
    cv::normalize(m, u8, 0, 255, cv::NORM_MINMAX, CV_8U);
    cv::applyColorMap(u8, renk, cv::COLORMAP_INFERNO);
    cv::resize(renk, renk, {}, olcek, olcek, cv::INTER_NEAREST);
    // Sol kenarda her ton selesinin gerçek rengi (S=V=255)
    cv::Mat serit(renk.rows, 24, CV_8UC3);
    for (int h = 0; h < hSele; ++h) {
        cv::Mat hsv(1, 1, CV_8UC3, cv::Scalar((h + 0.5) * 180.0 / hSele, 255, 255)), bgr;
        cv::cvtColor(hsv, bgr, cv::COLOR_HSV2BGR);
        serit(cv::Rect(0, h * olcek, 24, olcek)).setTo(bgr.at<cv::Vec3b>(0, 0));
    }
    cv::Mat c;
    cv::hconcat(serit, renk, c);
    return c;
}

// 3B histogramın en dolu hücrelerini renk örnekleri olarak gösterir
cv::Mat enDoluRenkler(const Vektor& v, int sele, int adet, Rapor& r) {
    std::vector<size_t> idx(v.size());
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + adet, idx.end(), [&](size_t a, size_t b) { return v[a] > v[b]; });
    cv::Mat c(90, adet * 90, CV_8UC3, cv::Scalar(255, 255, 255));
    double w = 256.0 / sele;
    for (int i = 0; i < adet; ++i) {
        size_t k = idx[i];
        int b = static_cast<int>(k / (sele * sele)), g = static_cast<int>(k / sele % sele), rr = static_cast<int>(k % sele);
        cv::Scalar renk((b + 0.5) * w, (g + 0.5) * w, (rr + 0.5) * w);
        cv::rectangle(c, cv::Rect(i * 90 + 5, 5, 80, 60), renk, cv::FILLED);
        cv::putText(c, fmt("%.1f%%", 100 * v[k]), {i * 90 + 12, 84}, cv::FONT_HERSHEY_SIMPLEX, 0.5, {0, 0, 0}, 1,
                    cv::LINE_AA);
        r.satir(fmt("  %d. hucre (b,g,r)=(%d,%d,%d)  merkez renk BGR=(%3.0f,%3.0f,%3.0f)  oran %.4f", i + 1, b, g, rr,
                    renk[0], renk[1], renk[2], v[k]));
    }
    return c;
}

struct VektorTipi {
    std::string ad;
    std::function<Vektor(const cv::Mat&, int)> kendi, opencv;
    std::function<size_t(int)> boyut;
};

}  // namespace

int main(int argc, char** argv) {
    std::string veri = argVeya(argc, argv, 1, "veri");
    std::string cikti = argVeya(argc, argv, 2, "sonuclar");
    klasorHazirla(cikti);
    Rapor r;

    cv::Mat img = oku(veri + "/kahve.png");
    cv::Rect roiR(180, 25, 230, 230);   // fincan
    if (argc >= 7) roiR = cv::Rect(std::stoi(argv[3]), std::stoi(argv[4]), std::stoi(argv[5]), std::stoi(argv[6]));
    roiR &= cv::Rect(0, 0, img.cols, img.rows);
    cv::Mat roi = img(roiR);

    r.satir("=== Gorev 1: ROI renk histogrami -> oznitelik vektoru ===");
    r.satir(fmt("Goruntu: kahve.png %dx%d, ROI (x,y,w,h) = (%d,%d,%d,%d), %d piksel", img.cols, img.rows, roiR.x,
                roiR.y, roiR.width, roiR.height, static_cast<int>(roi.total())));
    cv::imwrite(cikti + "/g1_roi.png", roiCiz(img, roiR, "ROI: fincan"));
    cv::imwrite(cikti + "/g1_roi_kesit.png", roi);

    // ---------------------------------------------------------------------
    // 1. Vektörler
    // ---------------------------------------------------------------------
    const int nMarj = 16, n3B = 8, nH = 30, nS = 32;
    Vektor vMarj = renkHistMarjinal(roi, nMarj);
    Vektor v3B = renkHist3B(roi, n3B);
    Vektor vHS = renkHistHS(roi, nH, nS);

    auto ozet = [&](const std::string& ad, const Vektor& v) {
        size_t sifirOlmayan = std::count_if(v.begin(), v.end(), [](double e) { return e > 0; });
        r.satir(fmt("%-34s boyut %6zu  toplam %.6f  sifir olmayan %5zu (%.1f%%)", ad.c_str(), v.size(), toplam(v),
                    sifirOlmayan, 100.0 * sifirOlmayan / v.size()));
    };
    r.satir("\n--- Oznitelik vektorleri (L1 normalize, toplam = 1) ---");
    ozet(fmt("a) marjinal BGR, %d sele/kanal", nMarj), vMarj);
    ozet(fmt("b) ortak 3B BGR, %d sele/kanal", n3B), v3B);
    ozet(fmt("c) HSV H-S, %dx%d sele", nH, nS), vHS);

    r.satir(fmt("\na) marjinal BGR vektoru (%zu deger, sira: B0..B15, G0..G15, R0..R15):", vMarj.size()));
    for (int k = 0; k < 3; ++k) {
        std::string s = fmt("   %c:", "BGR"[k]);
        for (int i = 0; i < nMarj; ++i) s += fmt(" %.4f", vMarj[static_cast<size_t>(k) * nMarj + i]);
        r.satir(s);
    }
    r.satir("   Yorum: R kanali 192-255 araliginda (R12-R15) yogun: kirmizi fincan ve krem rengi kahve.");
    r.satir("   B kanalinin tepesi B0'da (0-15): golgedeki koyu kirmizi bolgeler. B13 ve G14'teki ikinci");
    r.satir("   tepeler fincanin beyaz ic yuzeyi (3B histogramin 3. ve 5. hucreleri de bu beyazi gosteriyor).");

    r.satir(fmt("\nb) ortak 3B histogramin en dolu 8 hucresi (%d^3 = %zu hucre):", n3B, v3B.size()));
    cv::Mat renkOrnek = enDoluRenkler(v3B, n3B, 8, r);

    std::vector<std::string> adMarj;
    for (int k = 0; k < 3; ++k)
        for (int i = 0; i < nMarj; ++i) adMarj.push_back(fmt("%c%d", "BGR"[k], i));
    csvYaz(cikti + "/g1_vektor_marjinal_bgr16.csv", vMarj, adMarj);
    csvYaz(cikti + "/g1_vektor_3b_bgr8.csv", v3B);
    csvYaz(cikti + "/g1_vektor_hs30x32.csv", vHS);

    // ---------------------------------------------------------------------
    // 2. Görselleştirme
    // ---------------------------------------------------------------------
    {
        std::vector<std::string> kat;
        for (int i = 0; i < nMarj; ++i) kat.push_back(fmt("%d-%d", i * 256 / nMarj, (i + 1) * 256 / nMarj - 1));
        std::vector<Vektor> seri(3, Vektor(nMarj));
        for (int k = 0; k < 3; ++k)
            for (int i = 0; i < nMarj; ++i) seri[k][i] = vMarj[static_cast<size_t>(k) * nMarj + i];
        double ust = *std::max_element(vMarj.begin(), vMarj.end()) * 1.1;
        cv::Mat graf = cubukGrafik(kat, seri, {"B (mavi)", "G (yesil)", "R (kirmizi)"},
                                   "a) Marjinal BGR histogrami: 3 x 16 = 48 boyutlu vektor", 0, ust, {1000, 420}, true,
                                   {{200, 90, 30}, {60, 160, 60}, {40, 40, 210}});
        cv::imwrite(cikti + "/g1_histogram_marjinal.png", graf);

        cv::Mat hs = baslikEkle(hsIsiHaritasi(vHS, nH, nS), "c) H-S histogrami (satir: ton, sutun: doygunluk)", 0.5);
        cv::imwrite(cikti + "/g1_histogram_hs.png", hs);
        cv::imwrite(cikti + "/g1_3b_en_dolu_renkler.png",
                    baslikEkle(renkOrnek, "b) 3B histogramin en dolu 8 hucresi (hucre merkez rengi)", 0.5));

        cv::Mat ust1 = panel({baslikEkle(roiCiz(img, roiR, "ROI"), "Goruntu ve ROI"), baslikEkle(roi, "ROI")}, 2, 640, 460);
        cv::Mat alt1 = panel({graf}, 1, 1280, 460);
        cv::Mat alt2 = panel({hs, baslikEkle(renkOrnek, "3B: en dolu 8 hucre", 0.5)}, 2, 640, 460);
        cv::Mat p;
        cv::vconcat(std::vector<cv::Mat>{ust1, alt1, alt2}, p);
        cv::imwrite(cikti + "/g1_panel.png", p);
    }

    // ---------------------------------------------------------------------
    // 3. Doğrulama: cv::calcHist ile karşılaştırma
    // ---------------------------------------------------------------------
    std::vector<VektorTipi> tipler = {
        {"marjinal BGR", renkHistMarjinal, cvRenkHistMarjinal, [](int n) { return size_t(3) * n; }},
        {"ortak 3B BGR", renkHist3B, cvRenkHist3B, [](int n) { return size_t(n) * n * n; }},
        {"HSV H-S (n x n)", [](const cv::Mat& m, int n) { return renkHistHS(m, n, n); },
         [](const cv::Mat& m, int n) { return cvRenkHistHS(m, n, n); }, [](int n) { return size_t(n) * n; }},
    };
    r.satir("\n--- Dogrulama: kendi sayimimiz ile cv::calcHist ---");
    r.satir("Ayni ROI, ayni sele sayisi; ikisi de L1 normalize. Fark 0 ise birebir ayni.");
    r.satir(fmt("%-16s %5s %8s %14s %12s %12s", "vektor", "sele", "boyut", "en buyuk fark", "kendi (ms)",
                "calcHist (ms)"));
    bool hepsiAyni = true;
    for (auto& t : tipler)
        for (int n : {4, 8, 16, 32, 64}) {
            if (t.ad == "ortak 3B BGR" && n > 32) continue;   // 64^3 = 262144 hücre, gereksiz büyük
            Vektor a = t.kendi(roi, n), b = t.opencv(roi, n);
            double fark = enBuyukFark(a, b);
            hepsiAyni = hepsiAyni && fark == 0.0;
            double ms1 = enKisaSure([&] { t.kendi(roi, n); }, 15);
            double ms2 = enKisaSure([&] { t.opencv(roi, n); }, 15);
            r.satir(fmt("%-16s %5d %8zu %14.3g %12.3f %12.3f", t.ad.c_str(), n, a.size(), fark, ms1, ms2));
        }
    // H için 180'e tam bölünmeyen sele sayısı da denenir (seleBul formülünün doğruluğu)
    {
        double fark = enBuyukFark(renkHistHS(roi, 7, 9), cvRenkHistHS(roi, 7, 9));
        hepsiAyni = hepsiAyni && fark == 0.0;
        r.satir(fmt("%-16s %5s %8d %14.3g   (180 ve 256 sele sayisina tam bolunmuyor)", "HSV H-S 7x9", "7x9", 63,
                    fark));
    }
    r.satir(hepsiAyni ? "SONUC: butun durumlarda kendi vektorumuz cv::calcHist ile birebir ayni (fark = 0)."
                      : "SONUC: fark var, kontrol edilmeli!");
    r.satir("Sure: calcHist optimize (SIMD, paralel) oldugu icin daha hizli; kendi kodumuz tanimi birebir uygular.");

    // ---------------------------------------------------------------------
    // 4. Parametre analizi
    // ---------------------------------------------------------------------
    std::vector<cv::Mat> diger = {oku(veri + "/kedi.png"), oku(veri + "/tugla.png")};
    std::vector<Ornek> kume = degerlendirmeKumesi(img, roiR, diger, 30);
    size_t pozSayisi = std::count_if(kume.begin(), kume.end(), [](const Ornek& o) { return o.ayni; });
    r.satir("\n--- Parametre analizi ---");
    r.satir(fmt("Degerlendirme kumesi: %zu pozitif (ayni ROI'nin bozulmus halleri), %zu negatif (baska bolgeler).",
                pozSayisi, kume.size() - pozSayisi));
    r.satir("Pozitifler: kaydirma 4/8/16 px, parlaklik, kontrast, dondurme 10/20, olcek 0.9/1.1, bulaniklik, gurultu, JPEG.");
    r.satir("Negatifler: kahve.png'de ROI ile ortusmeyen 15 bolge, kedi.png'den 7, tugla.png'den 7 bolge.");
    r.satir("Olcut: Bhattacharyya uzakligi (histogram karsilastirmada standart; Gorev 3'te diger olcutler).");
    r.satir("AUC: rastgele bir pozitifin rastgele bir negatiften sorguya daha yakin olma olasiligi (1 = mukemmel).");
    r.satir("Ayirma payi > 0: tek bir esikle butun ornekler dogru ayrilir.");

    // 4a. Sele sayısı
    r.satir("\n4a) Sele sayisinin etkisi");
    r.satir(fmt("%-16s %5s %8s %8s %12s %16s %16s", "vektor", "sele", "boyut", "AUC", "ayirma payi",
                "ort. poz. uzak.", "ort. neg. uzak."));
    std::vector<std::string> kat;
    std::vector<Vektor> aucSeri(tipler.size());
    const std::vector<int> seleler = {4, 8, 16, 32, 64};
    for (int n : seleler) kat.push_back(fmt("%d sele", n));
    for (size_t ti = 0; ti < tipler.size(); ++ti) {
        auto& t = tipler[ti];
        for (int n : seleler) {
            if (t.ad == "ortak 3B BGR" && n > 32) {
                aucSeri[ti].push_back(0);
                continue;
            }
            Vektor q = t.kendi(roi, n), poz, neg;
            for (auto& o : kume) (o.ayni ? poz : neg).push_back(bhattacharyya(q, t.kendi(o.roi, n)));
            double A = auc(poz, neg);
            aucSeri[ti].push_back(A);
            r.satir(fmt("%-16s %5d %8zu %8.3f %12.3f %16.3f %16.3f", t.ad.c_str(), n, t.boyut(n), A,
                        ayirmaPayi(poz, neg), toplam(poz) / poz.size(), toplam(neg) / neg.size()));
        }
    }
    r.satir("Yorum: sele sayisi arttikca vektor uzar ve ayrinti artar, ama AUC her uc vektorde de duser");
    r.satir("(marjinal 0.957 -> 0.899, 3B 0.937 -> 0.882, H-S 0.937 -> 0.851). Kucuk bozulmalar (gurultu, JPEG,");
    r.satir("bulaniklik, kaydirma) pikselleri komsu selelere tasir; sele daraldikca bu daha cok sele degisimi");
    r.satir("demektir ve pozitiflerin uzakligi buyur. 3B histogram en hizli bozulur: hucre sayisi n^3 ile artar,");
    r.satir("her hucreye az piksel duser. Hicbir ayarda ayirma payi > 0 degil: parlaklik orneginde (0.6I+40)");
    r.satir("her renk histogrami baska bir bolge kadar uzaklasiyor (4b). Renk tek basina yetmez, Gorev 2'de doku");
    r.satir("ve sekil eklenir. Oneri: 8 sele. H-S'de 4 ile ayni AUC'yi verip 4 kat ayrinti tasir; birlesik");
    r.satir("vektorde H-S 8x8 (64 boyut) kullanildi. Ornek gosterim icin marjinalde 16 sele kullanildi.");
    cv::imwrite(cikti + "/g1_sele_analizi.png",
                cubukGrafik(kat, aucSeri, {"marjinal BGR", "ortak 3B BGR", "HSV H-S"},
                            "Sele sayisina gore AUC (Bhattacharyya, 3B'de 64 sele hesaplanmadi)", 0.5, 1.0,
                            {900, 420}));

    // 4b. Renk uzayı: parlaklık değişimine dayanıklılık
    r.satir("\n4b) Renk uzayi ve isik degisimi (16 sele; HS icin 16x16)");
    r.satir("Uzaklik / medyan negatif uzaklik: 0 = ayni, 1 = tipik baska bir bolge kadar farkli.");
    std::vector<std::pair<std::string, cv::Mat>> isik;
    {
        cv::Mat a;
        for (double k : {0.5, 0.7, 1.3}) {
            roi.convertTo(a, -1, k, 0);
            isik.push_back({fmt("%.1f x I", k), a.clone()});
        }
        roi.convertTo(a, -1, 1.0, 40);
        isik.push_back({"I + 40", a.clone()});
        cv::Mat f, g;
        roi.convertTo(f, CV_32FC3, 1 / 255.0);
        cv::pow(f, 1.5, g);
        g.convertTo(a, CV_8UC3, 255);
        isik.push_back({"gama 1.5", a.clone()});
    }
    std::string bas = fmt("%-16s", "vektor");
    for (auto& [ad, m] : isik) bas += fmt(" %10s", ad.c_str());
    r.satir(bas);
    std::vector<Vektor> isikSeri;
    for (auto& t : tipler) {
        Vektor q = t.kendi(roi, 16), neg;
        for (auto& o : kume)
            if (!o.ayni) neg.push_back(bhattacharyya(q, t.kendi(o.roi, 16)));
        std::nth_element(neg.begin(), neg.begin() + neg.size() / 2, neg.end());
        double medyan = neg[neg.size() / 2];
        std::string s = fmt("%-16s", t.ad.c_str());
        Vektor seri;
        for (auto& [ad, m] : isik) {
            double d = bhattacharyya(q, t.kendi(m, 16)) / medyan;
            seri.push_back(d);
            s += fmt(" %10.3f", d);
        }
        isikSeri.push_back(seri);
        r.satir(s);
    }
    {
        std::vector<std::string> k;
        for (auto& [ad, m] : isik) k.push_back(ad);
        cv::imwrite(cikti + "/g1_isik_dayanikliligi.png",
                    cubukGrafik(k, isikSeri, {"marjinal BGR", "ortak 3B BGR", "HSV H-S"},
                                "Isik degisiminde uzaklik / medyan negatif uzaklik (kucuk = dayanikli)", 0, 1.2,
                                {900, 420}));
    }
    r.satir("Yorum: H-S histogrami carpimsal karartmada (0.5I, 0.7I) neredeyse hic degismiyor (0.05): H ve S,");
    r.satir("R:G:B oranina baglidir ve V kullanilmaz. BGR histogramlarinda ayni karartma butun kutleyi baska");
    r.satir("selelere tasir, uzaklik tipik baska bir bolgeyi gecer (> 1). 1.3I'da ise kirmizi kanal 255'te");
    r.satir("doyar (kirpilir), oran bozulur ve H-S de etkilenir. Toplamsal degisimde (I+40) H-S en KOTU");
    r.satir("sonucu verir (1.40): sabit eklemek S = (max-min)/max degerini buyuk olcude dusurur. Yani hicbir");
    r.satir("renk vektoru her isik degisimine dayanikli degildir; Gorev 2'de doku/sekil vektorleri eklenir.");

    // 4c. ROI boyutu ve normalizasyon
    r.satir("\n4c) ROI boyutu ve L1 normalizasyonu (marjinal BGR, 16 sele)");
    r.satir("ROI merkezi sabit, kenar uzunlugu olceklenir. Normalize edilmemis (ham sayim) ve normalize vektorlerin");
    r.satir("orijinal ROI vektorune L1 uzakligi:");
    r.satir(fmt("%8s %10s %22s %22s", "olcek", "piksel", "ham sayim L1 (piksel)", "normalize L1 (0..2)"));
    Vektor hamQ = renkHistMarjinal(roi, 16);
    for (auto& e : hamQ) e *= 3.0 * roi.total();
    for (double o : {0.5, 0.75, 1.0, 1.25}) {
        int w = static_cast<int>(roiR.width * o), h = static_cast<int>(roiR.height * o);
        cv::Rect q(roiR.x + (roiR.width - w) / 2, roiR.y + (roiR.height - h) / 2, w, h);
        q &= cv::Rect(0, 0, img.cols, img.rows);
        Vektor n = renkHistMarjinal(img(q), 16), ham = n;
        for (auto& e : ham) e *= 3.0 * q.area();
        r.satir(fmt("%8.2f %10d %22.0f %22.3f", o, q.area(), manhattan(hamQ, ham), manhattan(renkHistMarjinal(roi, 16), n)));
    }
    r.satir("Yorum: ham sayimda uzaklik piksel sayisiyla buyur (on binler), farkli boyuttaki ROI'ler");
    r.satir("karsilastirilamaz. L1 normalizasyonundan sonra vektor bir olasilik dagilimidir ve uzaklik sadece");
    r.satir("renk dagilimindaki degisimi olcer: 0.75 ve 1.25'te ROI'ye giren/cikan tabak ve masa pikselleri");
    r.satir("(0.30-0.35), 0.5'te ise ROI sadece fincanin icini kapsadigi icin dagilim gercekten degisir (0.73).");

    r.kaydet(cikti + "/g1_rapor.txt");
    std::cout << "\nCiktilar: " << cikti << "/g1_*\n";
    return 0;
}
