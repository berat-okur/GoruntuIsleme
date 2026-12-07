// Görev 3 - HOG (Histogram of Oriented Gradients) öznitelikleri.
//
// hogHesapla (ortak/oz_ortak.hpp), Dalal & Triggs 2005:
//   1. Gradyan: [-1 0 1] çekirdeği ile gx, gy; büyüklük ve yön (0..180°).
//   2. 8x8 hücreler, 9 yön selesi. Her piksel kendi selesine büyüklüğü
//      kadar oy verir; oy iki komşu seleye doğrusal paylaştırılır.
//   3. 2x2 hücrelik bloklar kayarak L2-Hys ile normalize edilir
//      (L2 normalize, 0.2'de kırp, tekrar normalize). Bu adım ışık ve
//      kontrast değişimine karşı dayanıklılık sağlar.
//   4. Bütün bloklar uç uca eklenir: öznitelik vektörü.
// Karşılaştırma için cv::HOGDescriptor ile 64x128 pencere de hesaplanır.
//
// Çıktılar: sonuclar/g3_hog_kahve.png, g3_hog_panel.png, g3_hog_hucre_yakin.png,
//           g3_rapor.txt
#include "../ortak/oz_ortak.hpp"

using namespace oz;

int main(int argc, char** argv) {
    std::string veri = argVeya(argc, argv, 1, "veri");
    std::string cikti = argVeya(argc, argv, 2, "sonuclar");
    klasorHazirla(cikti);
    Rapor r;

    cv::Mat renkli = oku(veri + "/kahve.png");
    cv::Mat gri = okuGri(veri + "/kahve.png");

    Sure t;
    HogSonuc h = hogHesapla(gri);
    double ms = t.ms();
    size_t beklenen = static_cast<size_t>(h.hy - 1) * (h.hx - 1) * 4 * 9;
    r.satir(fmt("Goruntu %dx%d, hucre 8x8, 9 yon selesi, blok 2x2 hucre, L2-Hys", gri.cols, gri.rows));
    r.satir(fmt("hucre izgarasi %dx%d, blok sayisi %dx%d", h.hx, h.hy, h.hx - 1, h.hy - 1));
    r.satir(fmt("oznitelik vektoru uzunlugu: %zu (= %d*%d blok * 4 hucre * 9 sele = %zu), %.1f ms", h.vektor.size(),
                h.hy - 1, h.hx - 1, beklenen, ms));

    cv::Mat hogImg = hogCiz(h);
    cv::imwrite(cikti + "/g3_hog_kahve.png", hogImg);

    // cv::HOGDescriptor: varsayılan 64x128 pencere, 8x8 hücre, 16x16 blok, 9 sele
    cv::HOGDescriptor hd;
    cv::Mat pencere;
    cv::resize(gri(cv::Rect(220, 100, 100, 200)), pencere, {64, 128});
    std::vector<float> d;
    hd.compute(pencere, d);
    r.satir(fmt("cv::HOGDescriptor (64x128 pencere) vektor uzunlugu: %zu (= 7*15 blok * 4 hucre * 9 sele = 3780)",
                d.size()));

    // Dayanıklılık: aynı boyuttaki görüntülerin HOG vektörleri arasındaki kosinüs benzerliği
    cv::Mat karanlik, kay, don;
    cv::convertScaleAbs(gri, karanlik, 0.5, 20);
    cv::Mat M = (cv::Mat_<double>(2, 3) << 1, 0, 4, 0, 1, 0);
    cv::warpAffine(gri, kay, M, gri.size(), cv::INTER_NEAREST, cv::BORDER_WRAP);
    cv::warpAffine(gri, don, cv::getRotationMatrix2D({300, 200}, 30, 1), gri.size());
    r.satir("\nHOG vektoru kosinus benzerligi (1 = ayni):");
    r.satir(fmt("  orijinal vs 0.5*I + 20 (karanlik)  : %.3f", kosinus(h.vektor, hogHesapla(karanlik).vektor)));
    r.satir(fmt("  orijinal vs 4 piksel saga kaydirma : %.3f", kosinus(h.vektor, hogHesapla(kay).vektor)));
    r.satir(fmt("  orijinal vs 30 derece dondurme     : %.3f", kosinus(h.vektor, hogHesapla(don).vektor)));

    // Panel: giriş, büyüklük, yön, HOG, HOG görüntü üstünde
    cv::Mat buyukluk;
    double p99;
    {
        std::vector<float> v(h.buyukluk.begin<float>(), h.buyukluk.end<float>());
        std::nth_element(v.begin(), v.begin() + static_cast<long>(v.size() * 0.99), v.end());
        p99 = v[static_cast<size_t>(v.size() * 0.99)];
    }
    h.buyukluk.convertTo(buyukluk, CV_8U, 255.0 / p99);
    cv::Mat yon8, yonRenk;
    h.aci.convertTo(yon8, CV_8U, 179.0 / 180.0);
    std::vector<cv::Mat> hsv = {yon8, cv::Mat(gri.size(), CV_8U, cv::Scalar(255)),
                                cv::Mat(gri.size(), CV_8U, cv::Scalar(255))};
    cv::merge(hsv, yonRenk);
    cv::cvtColor(yonRenk, yonRenk, cv::COLOR_HSV2BGR);
    yonRenk.setTo(cv::Scalar(255, 255, 255), h.buyukluk < 20);   // zayıf gradyanlar boş

    cv::Mat ust;
    cv::Mat hogTam = cv::Mat::zeros(gri.size(), CV_8U);
    hogImg.copyTo(hogTam(cv::Rect(0, 0, hogImg.cols, hogImg.rows)));
    cv::cvtColor(gri, ust, cv::COLOR_GRAY2BGR);
    ust = ust * 0.6;
    ust.setTo(cv::Scalar(0, 120, 255), hogTam > 60);

    cv::imwrite(cikti + "/g3_hog_panel.png",
                panel({baslikEkle(renkli, "giris"), baslikEkle(buyukluk, "gradyan buyuklugu |grad I|"),
                       baslikEkle(yonRenk, "gradyan yonu 0..180 (renk), zayif gradyanlar beyaz"),
                       baslikEkle(hogImg, fmt("kendi HOG: 8x8 hucre, 9 sele, vektor %zu", h.vektor.size())),
                       baslikEkle(ust, "HOG cizgileri goruntunun ustunde")},
                      3, 620, 450));

    // Yakın plan: fincan kulpu ve kaşık, 8x8 hücre ızgarasıyla
    cv::Rect yakin(224, 176, 160, 128);
    cv::Mat izgara;
    cv::cvtColor(gri(yakin), izgara, cv::COLOR_GRAY2BGR);
    cv::resize(izgara, izgara, {}, 4, 4, cv::INTER_NEAREST);
    for (int x = 0; x <= izgara.cols; x += 32) cv::line(izgara, {x, 0}, {x, izgara.rows}, {0, 220, 255}, 1);
    for (int y = 0; y <= izgara.rows; y += 32) cv::line(izgara, {0, y}, {izgara.cols, y}, {0, 220, 255}, 1);
    // Yakın plan için hücreleri 32 piksel ölçekle yeniden çiz (daha okunur)
    HogSonuc hy;
    hy.hy = yakin.height / 8;
    hy.hx = yakin.width / 8;
    for (int cy = 0; cy < hy.hy; ++cy)
        for (int cx = 0; cx < hy.hx; ++cx)
            for (int k = 0; k < 9; ++k)
                hy.hucre.push_back(h.hucre[(static_cast<size_t>(yakin.y / 8 + cy) * h.hx + yakin.x / 8 + cx) * 9 + k]);
    cv::imwrite(cikti + "/g3_hog_hucre_yakin.png",
                panel({baslikEkle(izgara, "yakin plan, 8x8 hucre izgarasi"),
                       baslikEkle(hogCiz(hy, 9, 32), "ayni bolgenin HOG gosterimi (cizgi = kenar yonu)")},
                      2, 648, 560));

    r.kaydet(cikti + "/g3_rapor.txt");
    return 0;
}
