# Türkçe Konuşma Tanıma İçin Temel Konuşma Kodlayıcıları ile Büyük Dil Modellerinin Birleştirilmesi: Projektör İfade Gücü, Sınır Zenginleştirmesi ve LoRA İnce Ayarı Üzerine Kapsamlı Bir İnceleme

**Gökhan Ersoy**$^{1,2}$, **Necaattin Barışçı**$^{1}$  
$^{1}$*Gazi Üniversitesi, Teknoloji Fakültesi, Bilgisayar Mühendisliği Bölümü, Ankara, Türkiye*  
$^{2}$*Ankara Sosyal Bilimler Üniversitesi, Ankara, Türkiye*  
**E-posta & ORCID:** `gokhan.ersoy1@gazi.edu.tr` ([0000-0002-8759-554X](https://orcid.org/0000-0002-8759-554X)), `nbarisci@gazi.edu.tr` ([0000-0002-8762-5091](https://orcid.org/0000-0002-8762-5091))  
*17 Aralık 2026*

---

## Özet

Dondurulmuş konuşma kodlayıcılarını büyük dil modellerine (LLM) basit lineer projektörlerle bağlayan Çok Modlu Büyük Dil Modelleri (MLLM), İngilizce gibi yalıtkan dillerde güçlü transkripsiyon başarımı sergilemektedir. Ancak Türkçe gibi zengin morfolojiye sahip sondan eklemeli dillerde ardışık ek yapısı ve ses uyumları, lineer projeksiyonun tek başına aşamadığı bir akustik-dilbilimsel darboğaz yaratmaktadır. Bu çalışmada, 218.2 saatlik Türkçe Konuşma Kümesi (ISSAI_TSC_218) üzerinde projektör ifade gücü, sınır veri zenginleştirmesi ve parametre verimli LLM uyarlamasını inceleyen 17 farklı model konfigürasyonundan oluşan sistematik bir ampirik analiz ile ISSAI_TSC_218, Mozilla Common Voice Türkçe (CV-TR) ve METU 1.0 üzerinde tam bir $3 \times 3$ alan-içi ve sıfır-örnekli çapraz korpus değerlendirmesi sunulmaktadır. Elde edilen bulgular, lineer projektörlerin sondan eklemeli konuşmada yetersiz kaldığını göstermektedir: Çok dereceli akustik N-gram derinlemesine evrişimleri, parçalı zamansal dikkat alt-örneklemesi ile paralel çift yönlü yinelemeli (BiGRU), bölünmüş başlı yerel-küresel dikkat ve artık kollarını birleştiren 4 aşamalı çok kollu hibrit bir projektör, dondurulmuş Qwen2.5-7B-Instruct LLM altında Kelime Hata Oranını (WER) %13.22'den %12.27'ye düşürmektedir. Dilbilgisel ek kayıplarını azaltan kuyruk zenginleştirmesi (Tail-Augmentation) ve LoRA uyarlamasının entegre edilmesiyle geliştirilen önerilen bütünleşik modelimiz (`t5-ng-ta-ctx-tail-aug-lora`), alan-içi testte %11.43 WER ve %3.21 Karakter Hata Oranı (CER) elde ederek ince ayarlı Whisper-Large-v3 referansını 3.46 yüzdelik puan geride bırakmıştır; ayrıca sıfır-örnekli olarak 11.874 kayıtlık CV-TR'de %12.75 WER / %3.17 CER ve 4.769 kayıtlık METU 1.0 derleminde %15.52 ham / %14.46 temiz WER (%2.29 CER) elde etmiştir. Her derlemde alan-içi eğitildiğinde aynı `t5` mimarisi konuşmacı-ayrık METU 1.0 üzerinde harici dil modeli olmadan %8.38 WER / %2.57 CER (Zemberek destekli hibrit modelleri aşarak) ve CV-TR üzerinde %13.41 WER / %3.81 CER vermektedir. Tam $3 \times 3$ matris belirgin bir genelleme asimetrisi ortaya koymaktadır: ISSAI ile eğitilen `t5`, CV-TR test kümesinde alan-içi CV-TR eğitimini dahi geçmekte (%12.75 vs. %13.41 WER) ve harici sözlük veya dil modeli olmadan en düşük üç-derlem ortalamasını (%12.88 WER / %2.89 CER) sunmaktadır.

**Anahtar Kelimeler:** Otomatik Konuşma Tanıma, Türkçe ASR, Konuşma-Dil Modelleri, Çok Modlu LLM'ler, Modalite Hizalama Projektörleri, LoRA Uyarlaması, Çapraz Korpus Genellemesi, Sondan Eklemeli Diller.

---

## 1 Giriş

Otomatik Konuşma Tanıma (ASR), önemli bir mimari dönüşüm geçirmektedir. Geleneksel hibrit akustik-dil modelleri ve klasik uçtan uca diziden-diziye (Seq2Seq) mimariler (Bağlantıcı Zamansal Sınıflandırma (CTC) [1], Dinle, Dikkat Et ve Hecele (LAS) [2] ile Conformer Transdüserleri [3] gibi) yerlerini giderek Temel Modellere (örn. OpenAI Whisper [4]) ve MLLM'lere [5–9] bırakmaktadır. Kendi kendini denetleyen veya zayıf denetimli devasa konuşma kodlayıcılarının yüksek kapasiteli nedensel (autoregressive) LLM'ler ile eşleştirilmesi sayesinde konuşma tanıma; yalnızca çerçeve düzeyinde fonetik bir hizalama olarak değil, sürekli akustik temsillerden doğal dile açık uçlu bir modaliteler arası çeviri görevi olarak yeniden kavramsallaştırılmıştır. Bu gelişen paradigmada Ma ve ark. [5], minimalist bir hizalama tezi ortaya koymuştur: Karmaşık modal hizalama mekanizmalarının (Q-Former veya çapraz dikkat bağdaştırıcıları gibi) ve kapsamlı parametre verimli ince ayarların gereksiz olduğunu savunmuşlardır. Bunun yerine hem konuşma kodlayıcısının hem de LLM omurgasının dondurularak tek bir lineer ileri beslemeli katmanın eğitilmesinin, standart İngilizce kıyaslamalarında (örn. LibriSpeech [10]) uzman mimarileri geride bırakmak için yeterli olduğunu göstermişlerdir.

Ne var ki, bu minimalist varsayımın geçerliliği; İngilizce gibi yüksek kaynaklı, yalıtkan veya bükümlü dillerin ötesinde büyük ölçüde sınanmamış olarak kalmaktadır. Dünya genelinde 80 milyondan fazla insan tarafından konuşulan Türkçe, sondan eklemeli dil ailesini temsil etmekte ve benzersiz dilbilimsel ve hesaplamalı zorluklar barındırmaktadır [11]. Öncelikle Türkçe, değişmeyen bir kök morfem üzerine ardışık eklemelerle karmaşık tümceler kurar (örn. *“çöplüklerimizdekilerinkindenmiş”*, “apparently it belonged to the one among those in our garbage dumps”). Bu üretken birleşim, sonlu bir sözlükten geçerli yüzey biçimlerinden oluşan çok geniş bir uzay türeterek standart alt-kelime belirteçleyicilerinde ciddi Sözlük-Dışı (OOV) oranlarına ve belirteç parçalanmasına yol açar [12, 13]. Ayrıca dört yönlü ünlü uyumu (A-tipi ve I-tipi), ünsüz sertleşmesi ve ünsüz benzeşmesi gibi fonolojik kurallar, dilbilgisel eklerin kendilerinden önce gelen kök ünlülere ve ünsüzlere bağlı olarak fonetik gerçekleşmelerini dinamik biçimde değiştirmesine neden olur. Sözdizimsel ilişkiler, durum ekleri, zaman, olumsuzluk, kip ve kişi ekleri kelimelerin ve ifadelerin sonuna yığıldığından, konuşma-duraklama sınırlarına yakın küçük akustik belirsizlikler veya kuyruk kesilmeleri ciddi sözcük düzeyi hata yayılımına yol açar.

Türkçe konuşma tanıma üzerine son dönem literatürü bu zorluklara, her ikisi de temel darboğazlar sergileyen iki farklı yönden yaklaşmıştır. Bir taraftan, temel model uyarlama çalışmaları ISSAI_TSC_218'i [14] kullanarak Whisper-Large-v3 [4] üzerinde parametre verimli ince ayarları araştırmıştır. Özellikle Oyucu ve ark. [15]; akustik kodlayıcıyı dondurup kod çözücüye 8-bit tamsayı (INT8) kuantalamalı LoRA uygulamanın gerçek zamanlı Merkezi İşlem Birimi (CPU) dağıtımını sağladığını, ancak Whisper'ın dahili nedensel konuşma kod çözücüsünün (toplam 1.55B parametre) konuşma dilindeki morfosözdizimsel belirsizliklerin üstesinden gelmek için sınırlı dilsel akıl yürütme kapasitesine sahip olduğunu ve %14.89 WER'de platoya ulaştığını göstermiştir. Diğer taraftan, ISSAI_TSC_218 üzerinde sıfırdan eğitilen hibrit derin öğrenme mimarileri; Evrişimli Sinir Ağı (CNN), Çift Yönlü Uzun Kısa Vadeli Bellek (BiLSTM), Kapılı Yinelemeli Birim (GRU) ve Transformer modüllerini harici morfolojik dil modelleriyle birleştirmiştir. Görmez [16], böyle bir akustik ağı kural tabanlı Zemberek dil modeliyle [17] desteklemenin WER'i %11.50'den %8.40'a düşürdüğünü göstermiştir. Ancak Görmez kritik bir hata modunu tespit etmiştir: Zemberek kural tabanlı morfolojik normalizasyona ve yerel $n$-gram istatistiklerine dayandığından, sözlükte geçerli bir Türkçe kelime oluşturan fakat bağlamda hiçbir anlamsal anlam taşımayan akustik yanlış tanımaları düzeltememektedir (örn. *“Ama sadece bu bölümde dinleyicileri aldık”* cümlesinin *“Ama sadece bu bölümde dinde içleri aldık”* olarak yazılması). Sonuç olarak Görmez, gelecekteki atılımların üst düzey cümle anlambilimini kavrayabilen derin dil modellerinin entegre edilmesini gerektirdiğini açıkça vurgulamıştır.

Bu ikilemi çözmek amacıyla bu çalışma, LLM tabanlı ASR'nin üretken bağlamsal akıl yürütmesini sondan eklemeli konuşmanın yapısal gereksinimleriyle birleştirmektedir. Ma ve ark. [5] tarafından önerilen modüler konuşma-LLM hizalama yaklaşımından ilham alarak, minimalist bir lineer projektörün gerçekten yeterli olup olmadığını eleştirel biçimde inceliyor ve 17 model konfigürasyonundan oluşan yapılandırılmış bir paket boyunca Türkçe'ye uyarlanmış mimari ve veri odaklı geliştirmeleri sistematik olarak araştırıyoruz. İlk olarak, lineer bir projektörün (`t0`) ISSAI_TSC_218 üzerinde %13.22 WER'lik bir taban çizgisi elde etmesine rağmen yetersiz kaldığını göstererek sondan eklemeli konuşma için "yalnızca-lineer" hipotezini sorguluyoruz; çok dereceli 1D derinlemesine N-gram evrişimleri, parçalı zamansal dikkat alt-örneklemesi ile paralel çift yönlü GRU, bölünmüş başlı yerel-küresel dikkat ve artık kollarını birleştiren 4 aşamalı çok kollu hibrit bağlam projektörünün (`t3-ng-ta-ctx`) tanıtılması, herhangi bir LLM ağırlığını güncellemeden WER'i 0.95 yüzdelik puan azaltarak %12.27'ye düşürmektedir. İkinci olarak, Görmez [16] tarafından formüle edilen bağlamsal dil modelleme ihtiyacına yanıt vererek, 7.6 milyar parametreli talimat uyarlı bir LLM omurgasını (Qwen2.5-7B-Instruct [50]) uçtan uca bir çerçeveye entegre ediyor ve LoRA uyarlamasının ($r=16, \alpha=32$) %12 barajını aşarak alan içinde %11.43 WER ve %3.21 CER sağladığını gösteriyoruz. Üçüncü olarak, ifade sonu bürünsel sönümlemesini ve ek zayıflamasını sondan eklemeli konuşmada dilbilgisel bozulmanın birincil nedeni olarak tanımlıyor; ifade gövdesini koruyarak yalnızca son ek penceresini hedefleyen, küresel pertürbasyonları geride bırakıp güçlü karakter doğruluğu ve derlemler arası aktarım sağlayan dilbilimsel temelli ve sınır-odaklı bir çevrimiçi veri artırma stratejisi olan *İfade-Sonu Kuyruk Zenginleştirmesini* (*Utterance-Final Tail-Augmentation*) sunuyoruz. Dördüncü olarak, önerilen bütünleşik mimarimizi (`t5-ng-ta-ctx-tail-aug-lora`) ISSAI_TSC_218, CV-TR (11.874 test kaydı) ve METU 1.0 (4.769 kayıt; 118 temiz konuşmacılık ayrık bölüt) üzerinde hem alan-içi hem sıfır-örnekli olarak eğiten ve değerlendiren tam bir $3 \times 3$ üç-derlemli genelleme çalışması sunuyoruz. Konuşmacı-ayrık METU 1.0 üzerinde alan-içi eğitilen `t5`, harici dil modeli olmadan %8.38 WER / %2.57 CER elde ederek Zemberek destekli hibrit modelleri (%9.85 / %5.35) aşmakta; ISSAI ile eğitilen `t5` ise sıfır-örnekli CV-TR'de %12.75 WER (45.1 saatlik alan-içi CV-TR eğitimindeki %13.41'in önünde) ve METU 1.0'da %14.46 temiz WER (%2.29 CER) sunmaktadır.

Makalenin geri kalanı şu şekilde düzenlenmiştir. Bölüm 2 konuşma temel modellerini, MLLM'leri ve Türkçe ASR literatürünü özetler. Bölüm 3 modüler konuşma-LLM hattını, 4 aşamalı çok kollu hibrit bağlam projektörünü, İfade-Sonu Kuyruk Zenginleştirmesini ve LoRA uyarlamasını tanımlar. Bölüm 4 derlemleri, veri bölütlerini ve normalizasyon protokollerini açıklar. Bölüm 5, 17 ablasyon konfigürasyonu ile $3 \times 3$ aktarım matrisinin bulgularını sunar. Bölüm 6 sonuçları literatürle karşılaştırır, hesaplama maliyetlerini değerlendirir ve kısıtlar ile gelecek yönelimleri tartışır. Bölüm 7 sonuçları özetler.

---

## 2 İlgili Çalışmalar

Ham ses dalga biçimleri üzerinde kendi kendini denetleyen öğrenmenin ortaya çıkışı, akustik modellemeyi dönüştürmüştür. wav2vec 2.0 [18] gibi karşıtlamalı öğrenme çerçeveleri, XLSR [19] gibi diller arası temsiller ile HuBERT [20] ve WavLM [21] gibi maskeli tahmin modelleri; binlerce saatlik etiketlenmemiş konuşma üzerinde eğitilen akustik öznitelik çıkarıcıların diller arasında etkili bir şekilde aktarılan temsiller ürettiğini göstermiştir. Paralel olarak OpenAI Whisper [4], v1/v2 sürümlerinde 680.000 saat ve Large-v3 sürümünde yaklaşık 5 milyon saatlik zayıf denetimli çok dilli ses üzerinde kodlayıcı-kod çözücü dönüştürücüler eğitmiştir. Whisper 99 dilde sıfır-örnekli (zero-shot) transkripsiyon sergilemiş olsa da, düşük kaynaklı ve sondan eklemeli dillerdeki kutudan çıktığı haliyle başarımı sınırlı kalmaktadır; Türkçe'de Whisper-Large-v3 %18.81 sıfır-örnekli WER vermekte [15] ve dile özgü uyarlamayı zorunlu kılmaktadır.

Modern LLM'lerin (örn. LLaMA [22, 23] ve Qwen2.5 [50]) geniş dünya bilgisinden ve dilbilgisel akıl yürütmesinden yararlanmak amacıyla son araştırmalar, konuşma temel kodlayıcılarını yalnızca-kod çözücülü LLM omurgalarına bağlamaya odaklanmıştır. İlk sistemler karmaşık çok aşamalı hizalamaları araştırmıştır: SpeechGPT [24] sesi ayrık birimlere dönüştürürken; SALMONN [6], Qwen-Audio [7], AudioPaLM [8] ve komut tabanlı kod çözücüler [9] ses ve konuşma genelinde pencere düzeyinde Q-Former'lar ve çok görevli talimat ayarını incelemiştir. Ma ve ark. [5] SLAM-ASR'yi sunarak konuşma transkripsiyonu için bu tür karmaşık hizalama mekanizmalarına gerek olmadığını savunmuştur. Konuşma kodlayıcı çıktılarını alt-örnekleyerek (adım $k=5$) ve bunları dondurulmuş bir Vicuna-7B veya LLaMA-2 modeline tek bir 2 katmanlı lineer projeksiyon yoluyla besleyerek SLAM-ASR, İngilizce LibriSpeech üzerinde Conformer transdüserleri ve Whisper ile rekabetçi veya üstün bir başarım elde etmiştir. Ancak Ma ve ark. yalnızca İngilizceye odaklanmış ve lineer projeksiyonun tipolojik olarak farklı dillere genellenip genellenemeyeceğinin açık bir ampirik soru olarak kaldığını belirtmiştir.

Türkçe ASR araştırmaları tarihsel olarak Orta Doğu Teknik Üniversitesi (ODTÜ) Mikrofon Konuşma v 1.0 veri kümesi (5.55 sa) [41, 16] gibi parçalı, küçük ölçekli veri kümelerinden mustarip olmuştur. ISSAI_TSC_218 derleminin Mussakhojayeva ve ark. [14] tarafından yayınlanması, Türkçe konuşma işleme için ilk standartlaştırılmış, büyük ölçekli açık kaynaklı kıyaslamayı oluşturmuştur. ISSAI_TSC_218'i kullanan Görmez [16]; özel bir derin hibrit mimariyi (CNN, Tekrarlayan Yapay Sinir Ağı [RNN] ve Transformer katmanlarını birleştiren) harici bir Zemberek morfolojik dil modeli (LM) [17] ile birleştirmenin ifade düzeyinde değerlendirmede %8.40 WER elde ettiğini göstermiştir. Ancak ayrık, kural tabanlı bir LM'ye dayanmak anlamsal kör noktalar yaratmıştır. Paralel olarak Arslan [25], Türkçe ASR'deki fonetik ve yazım transkripsiyon hatalarını hafifletmek için Normalize Levenshtein mesafesi ve sözlük kısıtlamalarını kullanan çıktı düzeltme stratejilerini araştırmıştır. Daha sonra Oyucu ve ark. [15], Whisper-Large-v3 üzerinde parametre verimli ince ayarı (PEFT) incelemiş; kodlayıcıyı dondururken kod çözücüye 4-bit NormalFloat (NF4) LoRA ve CTranslate2 INT8 kuantalaması uygulamanın %14.89 WER elde ettiğini ve CPU gerçek zamanlı çıkarımını mümkün kıldığını göstermiştir. Eş zamanlı olarak Polat ve ark. [28] ve Taşar ve ark. [29], CV-TR üzerinde Whisper ve Wav2Vec2 üzerinde LoRA'yı araştırmış ve değişen veri bölütleri altında %8.16 ile %23.0 arasında WER değerleri bildirmiştir.

Çalışmamız bu araştırma hatları arasında köprü kurmaktadır: Whisper'ın kısıtlı kod çözücüsünü 7.6B talimat ayarlı çok dilli bir LLM (Qwen2.5-7B-Instruct [50]) ile değiştiriyor, ayrık kural tabanlı LM'leri ve statik son-düzelticileri uçtan uca çok modlu hizalama ile ikame ediyor, Türkçe için akustik-dilbilimsel projeksiyon darboğazını sistematik olarak çözüyor ve tekdüze ifade çapı konuşma artırmalarını (küresel hız değiştirme [49] ve SpecAugment [33] gibi) sondan eklemeli ek sınırlarına uyarlanmış özgün bir sınır-odaklı artırma paradigmasıyla genişletiyoruz.

---

## 3 Metodoloji ve Mimari

Bu bölüm, temel konuşma kodlayıcılarını sondan eklemeli konuşma tanıma için LLM'lerle birleştirmek üzere geliştirilen mimari çerçeveyi detaylandırmaktadır. İlk olarak modüler konuşma-LLM hattının resmi matematiksel formülasyonunu oluşturuyor, kuyruk zenginleştirmesi sınır modelleme stratejimizin yanı sıra çapraz modlu projeksiyon mimarileri yelpazesini tanıtıyor ve dile özgü metin normalizasyon protokollerini açıklıyoruz.

![Şekil 1: Önerilen Türkçe konuşma-LLM modelinin (`t5-ng-ta-ctx-tail-aug-lora`) bütünleşik uçtan uca mimarisi. Katman 1: Çevrimiçi İfade-Sonu Kuyruk Zenginleştirmesi, 128 bantlı Log-Mel çıkarımı ve dondurulmuş Whisper-Large-v3 kodlayıcısı (50 Hz, 1280 boyut). Katman 2: Eğitilebilir 4 aşamalı çok kollu hibrit projektör (37.56M parametre). Katman 3: Türkçe komut istemi birleştirme ve PEFT LoRA (r=16, α=32; 10.09M parametre; toplam 47.66M = %0.57) ile uyarlanan 28 katmanlı dondurulmuş Qwen2.5-7B-Instruct omurgası.](figures/fig_t5_architecture.png)

### 3.1 Temel MLLM Formülasyonu

Ma ve ark.'nın [5] modüler konuşma-LLM formülasyonunu takip ederek (Şekil 1), girdi konuşma dalga biçimi $X^S$, $H^S \in \mathbb{R}^{T \times d_{\text{enc}}}$ yüksek düzeyli akustik öznitelik temsillerini üretmek için önce dondurulmuş bir konuşma temel kodlayıcısından $f_{\text{enc}}$ geçirilir:

$$H^S = f_{\text{enc}}(X^S) = [h_1^S, h_2^S, \dots, h_T^S] \tag{1}$$

burada Whisper 100 Hz log-Mel spektrogramları çıkarır (25 ms pencere, 10 ms adım) ve adımlı evrişim gövdesi bunları 50 Hz'de $T$ çerçeveye (çerçeve başına 20 ms) alt-örnekler; Whisper-Large-v3 için $d_{\text{enc}} = 1280$'dir. LLM bağlam penceresi için dizi uzunluğunu azaltmak amacıyla, ardışık çerçeveler $k = 5$ alt-örnekleme faktörü ile birleştirilerek 10 Hz'de ($N = \lfloor T / k \rfloor$) sıkıştırılmış akustik belirteçler $Z^S \in \mathbb{R}^{N \times (k \cdot d_{\text{enc}})}$ ($d = 6400$) elde edilir:

$$z_i^S = h_{k \cdot i}^S \oplus h_{k \cdot i + 1}^S \oplus \dots \oplus h_{k \cdot i + k - 1}^S, \quad i \in [1, N] \tag{2}$$

Alt-örneklenmiş temsiller $Z^S$ (zamansal dikkatli projektörlerimizde öğrenilen parçalı ağırlık merkezinin $k=5$ çerçeveye eklenmesiyle $(k+1) \cdot d_{\text{enc}} = 7680$ boyutuna genişler; Şekil 1), eğitilebilir bir projektör $g_{\phi}$ aracılığıyla LLM gömme uzayına $\mathbb{R}^{d_{\text{llm}}}$ (28 katmanlı Qwen2.5-7B-Instruct omurgası için $d_{\text{llm}} = 3584$ [50]) haritalanır:

$$E^S = g_{\phi}(Z^S) \in \mathbb{R}^{N \times d_{\text{llm}}} \tag{3}$$

Konuşma gömmeleri $E^S$, talimat formatı kullanılarak metin istem belirteç gömmeleri $E^P$ ve hedef transkript belirteç gömmeleri $E^T$ ile birleştirilir:

$$\text{Input} = \text{Concat}\big(E^P_{\text{prefix}}, E^S, E^P_{\text{suffix}}, E^T\big) \tag{4}$$

Eğitim sırasında konuşma kodlayıcısının $f_{\text{enc}}$ tüm parametreleri dondurulmuş olarak kalır. Nedensel çapraz entropi kaybı, kesinlikle gerçek hedef transkript belirteçleri $E^T$ üzerinden hesaplanır:

$$\mathcal{L}_{\text{ASR}}(\theta, \phi) = - \sum_{j=1}^{M} \log P\big(y_j \mid y_{<j}, E^S, E^P; \theta, \phi\big) \tag{5}$$

burada $\phi$ projektör parametrelerini ve $\theta$ (LoRA uyarlaması altındaki) LLM eğitilebilir parametrelerini temsil eder.

**Yalnızca Projektör Eğitiminin Önemi ve Faydaları:** Çerçevemizin temel mimari ilkelerinden biri, hem konuşma kodlayıcısını hem de LLM omurgasını tamamen dondurarak ($\theta = \theta_0$) *yalnızca* hafif projektör modülünü ($g_{\phi}$) eğitmek suretiyle güçlü bir çapraz-modal hizalama kurmaktır. Bu yalnızca-projektör rejimi, tam model ince ayarına kıyasla dört kritik avantaj sunar: (i) *sıfır katastrofik unutma (zero catastrophic forgetting)*; LLM'nin ön-eğitimde kazandığı genel dünya bilgisi, akıl yürütme ve talimat izleme yetenekleri %100 korunur; (ii) *tak-çalıştır modülerlik ve depolama verimliliği*; üretim ortamında paylaşımlı tek bir dondurulmuş LLM örneğine milyarlarca parametreyi kopyalamak yerine yalnızca birkaç on megabaytlık kompakt bir projektör modülü takılarak Türkçe ASR yeteneği kazandırılabilir; (iii) *bellek ve veri verimliliği*; milyarlarca dondurulmuş parametre için gradyan ve optimizasyon durumu saklanmadığından tek Grafik İşlem Birimi (GPU) sistemlerinde 4-bit NF4 kuantizasyonla sorunsuz eğitim sağlanır ve orta ölçekli derlemlerde aşırı öğrenme (overfitting) baskılanır; (iv) *temiz deneysel izolasyon*; ilk on iki konfigürasyonumuzda akustik-dilbilimsel projektör tümevarımsal eğilimlerinin gerçek katkısı, dil modeli uyarlamasından tamamen bağımsız biçimde ölçülebilmektedir.

### 3.2 Projektör Mimari Yelpazesi, Ön İşleme ve Uyarlama

Morfolojik açıdan zengin sondan eklemeli konuşma için konuşmadan metne modaliteler arası hizalamayı sistematik olarak araştırmak amacıyla on yedi mimari konfigürasyondan oluşan geniş bir yelpaze yapılandırıyoruz. Bu yapılar; temel lineer projeksiyonları, özel akustik-dilbilimsel dikkat topolojilerini, çok dereceli evrişimli ve çok kollu hibrit bağlam projektörlerini, akustik ön işleme ve sınır duyarlı veri zenginleştirmelerini ve parametre verimli dil modeli uyarlamasını kapsamaktadır.

**Temel Lineer ve Çok Katmanlı Algılayıcı (MLP) Projektörleri (`t0`, `t1-mlp-lora`):** SLAM-ASR'nin [5] kurallı minimalist kurulumunu kopyalayan temel projektör (`t0`), her $k=5$ ardışık konuşma karesini bitiştirerek zamansal alt-örnekleme gerçekleştirir ($50\text{ Hz} \to 10\text{ Hz}$) ve ardından tek bir lineer projeksiyon matrisi uygular:

$$E^S = W_{\text{proj}} \cdot Z^S + b_{\text{proj}} \tag{6}$$

burada $W_{\text{proj}} \in \mathbb{R}^{(k \cdot d_{\text{enc}}) \times d_{\text{llm}}}$'dir. Modaliteler arası kazanımların yapılandırılmış akustik tümevarımsal eğilimlerden ziyade yalnızca doğrusal olmayan projektör kapasitesinden kaynaklanıp kaynaklanmadığını ayrıştırmak için 2 katmanlı bir MLP (`t1-mlp-lora`) formüle ediyoruz:

$$E^S = W_2 \cdot \text{ReLU}\big(W_1 \cdot Z^S + b_1\big) + b_2 \tag{7}$$

burada $W_1 \in \mathbb{R}^{(k \cdot d_{\text{enc}}) \times d_{\text{hidden}}}$, $W_2 \in \mathbb{R}^{d_{\text{hidden}} \times d_{\text{llm}}}$ ve $d_{\text{hidden}} = 2048$'dir (Ma ve ark.'daki [5] iki katmanlı MLP tabanıyla birebir).

**`t0` Üzerine İnşa Edilen Beş Temel Temsil Ekseni (`t1-ta`, `t1-sa`, `t1-pa`, `t1-ma`, `t1-ng`):** Dondurulmuş bir LLM altında hangi akustik-dilbilimsel tümevarımsal eğilimlerin sondan eklemeli projeksiyon darboğazını aşabileceğini sistematik olarak teşhis etmek amacıyla, doğrudan lineer taban çizgisinden (`t0`) başlayarak konuşma ve doğal dil işlemenin temel temsil seviyelerini kapsayan beş hedefli projektör topolojisi inşa ediyoruz:
1. **Zamansal Dikkat (Temporal Segment Network [TSN] Motivasyonu) (`t1-ta`):** Akustik zaman ekseninde çalışan ve TSN [38] parça-düzeyi modelleme paradigmasından esinlenen `t1-ta`, Türkçe'deki hızlı 40–60 ms'lik ekleri (örn. *"gel-di-m"* içindeki *-m*) ve patlamalı ünsüzleri seyreltebilen kör $k=5$ birleştirme yerine parçalı pencere içi zamansal dikkat havuzlaması ($s = v^\top \tanh(W x + b)$) uygular. Her pencere, pencere çerçeveleriyle birleştirilen dinamik dikkat ağırlıklı bir akustik ağırlık merkezi ($(k+1)\cdot d_{\text{enc}}$) hesaplar; ardından $\mathbb{R}^{d_{\text{llm}}}$ uzayına lineer projeksiyon ve ifade çapındaki fonotaktik bağımlılıklar ile ünlü uyumunu yakalayan 4 başlıklı ön-LayerNorm pencereler arası zamansal öz-dikkat bloğu gelir.
2. **Spektral Dikkat (`t1-sa`):** Akustik frekans ekseninde çalışan `t1-sa`, Türkçe büyük ve küçük ünlü uyumunu belirleyen ünlü formant yörüngelerini ($F_1, F_2, F_3$) hedefler. 1280 boyutlu kodlayıcı özellikleri 16 spektral alt-banda (her biri 80 boyutlu) bölünür. Alt-bantlar arası öz-dikkat temel frekans ($F_0$), üst harmonikler ve ünlü formantları arasındaki korelasyonları modellerken, Squeeze-and-Excitation (SE) kanal geçitleme bloğu [39] bilgilendirici formant bantlarını güçlendirir ve durağan arka plan gürültüsünü sönümler.
3. **Fonem Dikkati (Byte Latent Transformer [BLT] Motivasyonu) (`t1-pa`):** Akustik-fonetik arayüzde çalışan `t1-pa`, Türkçe'nin fonemik yazım doğasından ve katı alt-kelime parçalanmasından kaçınarak temsilleri ince taneli alt-belirteç birimlerine dayandıran BLT [40] gibi belirteçleyicisiz dinamik yama yaklaşımlarından motive olur. Ön-eğitimli LLM omurgasını değiştirmek yerine `t1-pa`, bu tümevarımsal eğilimi öğrenilebilir bir Türkçe fonetik prototip bankası ($C_{\text{phone}} \in \mathbb{R}^{N_p \times d_{\text{enc}}}$) içeren Fonetik Prototip Dikkati (PPA) aracılığıyla doğrudan projektöre enjekte eder; çerçeve-prototip çok başlıklı çapraz dikkatin ardından zamansal çerçeveler boyunca fonotaktik öz-dikkat işletir.
4. **Morfem Dikkati (Byte Pair Encoding [BPE] Telafisi) (`t1-ma`):** Morfolojik sınır düzeyinde çalışan `t1-ma`, sondan eklemeli Türkçe sözcükleri kök-ek sınırları yerine yüzey sıklığına göre bölen (örn. *"ev-ler-i-miz-den"* sözcüğünü keyfi parçalayan) BPE [12] gibi istatistiksel alt-kelime algoritmalarının morfolojik körlüğünü doğrudan ele alır. `t1-ma`, kısa çekim ekleri ($\approx 60\text{ ms}$), yapım ekleri ($\approx 100\text{ ms}$) ve sözcük kökleri ($\approx 220\text{ ms}$) ile eşleşen $\{3, 5, 11\}$ çekirdek boyutlarında paralel çok ölçekli 1D derinlemesine evrişimler konuşlandırır; ardından 128 öğrenilebilir morfolojik kategori yuvasına (kök, durum, iyelik, zaman/kip, kişi) karşı çapraz dikkat ve 4 başlıklı morfemler arası öz-dikkat uygular.
5. **Çok Dereceli Akustik N-Gram Dikkati (`t1-ng`):** Yerel fonotaktik ve eşseslenme (co-articulation) düzeyinde çalışan `t1-ng`, klasik $n$-gram yerel geçiş kısıtlarını (ünlü uyumu ve ünsüz benzeşmesi için kritik) doğrudan sürekli akustik uzaya içselleştirir. $K \in \{1, 3, 5, 9\}$ çekirdek boyutlarında (unigram [$\approx 20\text{ ms}$], bigram/difon [$\approx 60\text{ ms}$], trigram/hece çekirdeği [$\approx 100\text{ ms}$] ve 5-gram alt-kelime [$\approx 180\text{ ms}$] aralıklarını yakalayan) paralel çok dereceli akustik N-Gram derinlemesine 1D evrişimleri [30, 32] kullanır ve bunları öğrenilebilir bir softmax derece-kapılama yönlendiricisi ($\alpha = \text{softmax}(W_g H^S)$) ile birleştirir:

$$H_{\text{ng}} = \text{LayerNorm}\!\left(H^S + \gamma \cdot W_f \sum_{m} \alpha_m \odot B_m(H^S)\right) \tag{8}$$

$$E^S = \text{WindowMHSA}_{W=5}\!\big(\text{Linear}(\text{Downsample}_k(H_{\text{ng}}))\big) \tag{9}$$

burada $B_m$, $m$. akustik N-Gram dalını temsil eder ve $\text{WindowMHSA}_{W=5}$, LLM kod çözümü öncesinde yerel fonetik ve morfolojik kısıtları yakalamak üzere sıkıştırılmış $W=5$ belirteç ($\approx 500\text{ ms}$) üzerinde kayan pencereli öz-dikkat uygular.

**NGram-Zamansal Hibrit Projektör (`t2-ng-ta`):** Beş tek-eksenli keşfin ampirik sonucundan (akustik N-Gram eşseslenme [`t1-ng`] ve TSN esinli zamansal dikkatin [`t1-ta`] en güçlü iki tekil tümevarımsal eğilim olarak öne çıkması) yola çıkarak `t2-ng-ta`, `t1-ng`'nin çok dereceli akustik N-Gram evrişimlerini `t1-ta`'nın $k=5$ çerçeve segmentleri üzerindeki parçalı pencere içi zamansal dikkat havuzlaması ve dizi boyunca 4 başlıklı çift ölçekli (yerel-küresel) zamansal öz-dikkat ile birleştirir.

**Çok Kollu Hibrit Bağlam Projektörü (`t3-ng-ta-ctx`):** Görmez [16] tarafından gösterilen paralel çok kollu CNN–RNN–Transformer tümevarımsal eğilimlerinden motive olan `t3`, `t2-ng-ta` yapısını 4 aşamalı çok kollu bir hibrit projektöre genişletir (Şekil 1, Katman 2; 37.56M eğitilebilir parametre). Aşama 1'deki çok dereceli akustik N-Gram derinlemesine evrişimleri ($K \in \{1, 3, 5, 9\}$ [30, 32]) ile softmax derece-kapılaması ve Aşama 2'deki parçalı zamansal dikkat alt-örneklemesini ($k=5$, $50\text{ Hz} \to 10\text{ Hz}$, 5 çerçeve ile öğrenilmiş dikkat ağırlık merkezinin hibrit birleştirilmesiyle $Z^S \in \mathbb{R}^{N \times 7680}$) takiben Aşama 3, $Z^S$ tensörünü $d_b = 512$ boyutlu üç paralel bağlamsal kolda işler: (i) sürekli ardışık dalga momentumunu yakalayan 2 katmanlı Çift Yönlü GRU (yön başına 256 $\to 512$, LayerNorm, GELU) tabanlı *Yinelemeli Akustik Bellek Kolu*; (ii) lineer izdüşüm ($7680 \to 512$) ardından 2 başı yerel kayan pencere ($W=5$, $\approx 500\text{ ms}$) ve 2 başı tam ifade çapında küresel çalışan 4 başlıklı MHSA [34] + kapılı artık normalizasyon ve GELU FFN içeren *Çift Ölçekli Bölünmüş-Başlı Dikkat Kolu*; ve (iii) kesintisiz gradyan akışı ve ham öznitelik korunumu sağlayan *Artık Akustik Atlama Kolu* ($7680 \to 512$, LayerNorm, GELU). Son olarak Aşama 4, üç kolu birleştirir ($\mathbb{R}^{N \times 1536}$), LayerNorm uygular ve iki katmanlı bir GELU füzyon MLP'si ($1536 \to 2048 \to 3584$) ile LLM gömme uzayına aktarır.

**Ayrık Sözlük Kılavuzlu Çıktı Son-Düzeltmesi (`t4-ng-ta-ctx-postcorr`):** Akustik tahminlere ayrık son-işleme uygulama şeklindeki klasik Türkçe ASR paradigmasını değerlendirmek için `t4`, Arslan [25] tarafından öncülük edilen sözlük kılavuzlu çıktı düzeltme metodolojisini uygular. Bağlam duyarlı projektör tarafından üretilen hipotez metinleri üzerinde çalışan düzeltici, OOV belirteçlerini 179.258 ifadeli eğitim sözlüğüne karşı Normalize Levenshtein mesafesi kullanarak değerlendirir:

$$d(w_1, w_2) = \frac{\text{Levenshtein}(w_1, w_2)}{\max(|w_1|, |w_2|)} \tag{10}$$

Arslan'ın karar kuralları altında [25]: (i) sözlük-içi kelimeler kesinlikle korunur; (ii) adaylar yalnızca $d(w_1, w_2) \le 0.33$ olduğunda değerlendirilir; (iii) kısa işlevsel kelimeler ($|w| \le 3$, örneğin *“ve”*, *“de”* / *“da”*, *“mi”*) değişime karşı korunur; ve (iv) eşitlikler eğitim kümesi frekansıyla çözülür. Bu konfigürasyon, harici dizi-mesafesi sezgisellerinin modern MLLM mimarilerinde faydalı kalıp kalmadığını belirlemek için doğrudan bir karşılaştırmalı kontrol işlevi görür.

**Akustik Ön İşleme ve Çevrimiçi Öznitelik Zenginleştirmesi (`t1-preprocess`, `t1-feature-aug`):** Deneysel sesbilim ve bürünbilim literatürü, ifade sonundaki akustik bozulmanın rastlantısal bir gürültü değil, akıcı konuşmanın sistematik bir fizyolojik ve dilbilimsel özelliği olduğunu ortaya koymaktadır. Diller genelinde akciğer altı hava basıncı ($P_{sb}$), temel frekans ($F_0$) ve ses şiddeti ifade sonuna doğru doğal olarak düşer; bu durum konuşma bitiminden hemen önce zayıf, fısıltılı veya düzensiz sesletime yol açar [42, 43]. Paralel olarak, Lindblom'un Hiper- ve Hipo-artikülasyon (H&H) kuramı [46] ile indirgenmiş konuşma üzerine derlem-sesbilim çalışmaları [47], artan konuşma hızının ve bağlamsal öngörülebilirliğin fonetik indirgemeyi ve hece kısalmasını sistematik biçimde tetiklediğini; bunun da otomatik konuşma tanımadaki transkripsiyon hatalarının temel kaynaklarından biri olduğunu göstermektedir [48]. Özellikle Türkçe'de bu evrensel eğilimler iki dile özgü mekanizmayla pekişir: (i) artan konuşma hızı ve vurgusuz heceler artikülatör çakışması yoluyla yüksek ünlü kısalmasına ve ötümsüzleşmesine (yutulmasına) yol açar [45] ve (ii) Türkçe'nin yüklem öncesi odaklı Özne–Nesne–Yüklem (SOV) dizilimi nedeniyle ifade sonundaki çekimli yüklemler ve yoğun sondan eklemeli ek zincirleri hem perde hem de şiddet bakımından güçlü bir Odak Sonrası Sıkışmaya (*Post-Focal Compression*, PFC) uğrar [44]. Sonuç olarak Türkçe ifadelerin son %20–%35'indeki heceler ve ekler orantısız biçimde enerji kaybına, zamansal sıkışmaya ve fonetik sönümlenmeye maruz kalır. Bu ifade sonu bozulmasını sinyal şartlandırmadan hedefe yönelik veri zenginleştirmeye kadar kademeli olarak ele almak için önce iki temel dalga biçimi çözümü formüle ediyoruz:
1. **Akustik Ön İşleme (`t1-preprocess`):** Tepe sesleri kırpmadan sönen ifade sonu hecelerini dinamik olarak güçlendirmek için 25 ms RMS zarf takipçili Dinamik Aralık Sıkıştırma (DRC), Whisper için evrişimsel alıcı alan marjı sağlayan 300 ms kuyruk ve 100 ms başlangıç sessizlik tamponları ve kesirli artık kareleri ($T \pmod 5$) atmak yerine sıfır dolgu yapan kayıpsız bir çerçeve dolgulama modu (`projector_padding_mode: "pad"`) ile doğrudan sinyal düzeyinde iyileştirme dener.
2. **Çevrimiçi Öznitelik Zenginleştirmesi (`t1-feature-aug`):** Tüm ifade boyunca tekdüze hız değiştirme ($\{0.9\times, 1.0\times, 1.1\times\}$) [49], stokastik ses seviyesi kazanç ayarı ($\pm 4\text{ dB}$) ve standart SpecAugment [33] zaman-frekans maskelemesi ($T=35, F=15$) uygulayarak genel ifade çapı düzenlemenin kuyruk sönümlemesine karşı yeterli dayanıklılık sağlayıp sağlamadığını değerlendirir.

**Özgün İfade-Sonu Kuyruk Zenginleştirme Stratejisi (`t1-tail-aug`):** Türkçe gibi sondan eklemeli dillerde, cümle sonu ve kelime sonu konumları temel morfolojik bilgileri taşır: dilbilgisel durum ekleri, zaman/kip ekleri, ek-fiiller ve kişi ekleri köklerin kuyruğuna iliştirilir. Önceki ASR veri artırma yöntemleri dalga biçiminin tamamını tekdüze biçimde değiştirirken (küresel hız değiştirme [49] ve tekdüze SpecAugment [33]) ya da sentetik metinden-sese (TTS) yoluyla sözcüksel “uzun kuyruk” (*long-tail*) nadir kelime dağılımlarını hedeflerken, bürünsel sıkışma ile sondan eklemeli ekleşmenin kesiştiği zamansal ifade sınırını doğrudan hedefleyen bütünleşik bir akustik artırma yöntemi bulunmamaktadır. Genel zenginleştirme (`t1-feature-aug`) pertürbasyonları iç çerçevelere dağıtarak seyreltirken, deterministik DRC (`t1-preprocess`) sessiz eklerle birlikte arka plan gürültüsünü de yükselttiğinden, eğitim sırasında ifade gövdesini akustik olarak koruyarak ifade sonu fonem yutulmasını ve solunum enerjisi düşüşünü doğrudan simüle etmek üzere özgün bir veri-odaklı katkı olarak *İfade-Sonu Kuyruk Zenginleştirmesini* (*Utterance-Final Tail-Augmentation*, `t1-tail-aug`) sunuyoruz (Şekil 2). (Buradaki “kuyruk” [*tail*] terimi, istatistiksel “uzun kuyruk” kelime frekansı artırmasından ayrı olarak konuşma dalga biçiminin zamansal son %20–%35'lik bölümünü ifade eder.) Dosyaları çevrimdışı olarak statik biçimde çoğaltmak veya diskteki ham ses kayıtlarını değiştirmek yerine, hem `t1-feature-aug` hem de `t1-tail-aug` içindeki tüm artırma işlemleri eğitim veri yükleyicisinde *çevrimiçi (online / anlık)* uygulanır: veri kümesinin kayıt sayısı sabit kalırken her eğitim adımında ifadenin yeni bir stokastik akustik varyasyonu üretilir (doğrulama ve test aşamalarında ise tüm pertürbasyonlar kapatılır). Özellikle her ifadenin son %20–%35'lik kuyruk dilimini hedefleyen bu boru hattı üç bağımsız sınır-odaklı pertürbasyonu birleştirir: (i) *Kuyruk Hız Değiştirme* ($p=0.8$), sınırda klik sesi oluşmasını önleyen 40 ms lineer çapraz geçişle kuyruk dilimini seçici biçimde $1.15\times$–$1.35\times$ hızlandırır; (ii) *Kuyruk Enerji Sönümleme* ($p=0.8$), azalan ses şiddetini ve fısıltılı ekleri taklit etmek için $-3\text{ dB}$ ila $-8\text{ dB}$ arası doğrusal genlik zayıflatma rampası uygular; ve (iii) *Kuyruk Spektrogram Maskeleme* ($p=0.6$), zaman-frekans maskelemesini doğrudan kuyruktaki log-Mel çerçevelerinde yoğunlaştırır. Her bileşen dönem boyunca olasılıksal olarak uygulandığından, model hem bozulmamış bileşenleri hem de çeşitli sınır gerçekleşimlerini görerek projektörü ve LLM'i sıkıştırılmış, düşük enerjili son morfemlere sağlam biçimde odaklanmaya zorlar.

![Şekil 2: Hedefe Yönelik Kuyruk Zenginleştirme boru hattının (`t1-tail-aug`) deterministik Dinamik Aralık Sıkıştırması (`t1-preprocess`) ile karşılaştırılması. Üst: korunan ifade gövdesine karşılık hedef son %20–%35 ek penceresini ($p=0.8$) vurgulayan normalize akustik zarf. Alt: sondan eklemeli ek yutulmasını önlemek için tasarlanan üç yerel çevrimiçi pertürbasyon (kuyruk hızlandırma $1.15\times$–$1.35\times$ / 40 ms çapraz geçiş, solunum enerjisi sönümleme $-3\text{ dB}$ ila $-8\text{ dB}$ ve kuyruk log-Mel spektrogram maskelemesi).](figures/fig_tail_augmentation.png)

**Parametre Verimli LLM Omurga Uyarlaması (LoRA):** Yalnızca projektör eğitimi LLM ağırlıklarını $\theta_0$ tamamen dondurulmuş tutsa da, Türkçe'nin karmaşık sözdizimsel bağımlılıkları dil modeli uzmanlaşmasından faydalanır. 7.6B bir LLM'in tam ince ayarı hesaplama açısından aşırı maliyetlidir ve yıkıcı unutmaya yatkındır. Temel parametre-verimli transfer öğrenme mimarileri [26] üzerine inşa ederek, LoRA'yı [27, 35] Qwen2.5-7B-Instruct omurgasına [50] entegre ediyoruz. Dondurulmuş bir $W_0 \in \mathbb{R}^{d \times k}$ projeksiyon matrisi için ağırlık güncellemesi düşük dereceli ayrıştırma yoluyla parametrelendirilir:

$$W = W_0 + \Delta W = W_0 + \frac{\alpha}{r} B \cdot A \tag{11}$$

burada $A \in \mathbb{R}^{r \times k}$, $B \in \mathbb{R}^{d \times r}$, derece $r = 16$, ölçekleme faktörü $\alpha = 32$ ve LoRA dropout $0.05$'tir. LoRA bağdaştırıcıları, Qwen2.5-7B-Instruct'ın 28 Gruplanmış-Sorgu Dikkatli (GQA) dönüştürücü katmanının tamamında sorgu, anahtar, değer ve çıktı projeksiyon katmanlarına ($W_q, W_k, W_v, W_o$) uygulanır ve yalnızca 10.09M eğitilebilir bağdaştırıcı parametresi ekler. Önerilen birleşik modelimiz `t5-ng-ta-ctx-tail-aug-lora` içinde 4 aşamalı çok kollu hibrit projektör (37.56M parametre), İfade-Sonu Kuyruk Zenginleştirmesi ve LLM LoRA bağdaştırıcıları (10.09M parametre) uçtan uca birlikte eğitilir (toplam 47.66M eğitilebilir parametre; 8.30B bileşik modelin %0.57'si).

**$2 \times 2$ Faktöriyel Ablasyon Matrisi:** LoRA uyarlaması altında projektör ifade gücü ile sınır artırmasının bireysel ve etkileşimli etkilerini (lineer ve 2 katmanlı MLP kapasite kontrolleriyle birlikte) sistematik olarak ayrıştırmak için projektör topolojisini (Lineer Projektör vs. Çok Kollu Hibrit Bağlam Projektörü) İfade-Sonu Kuyruk Zenginleştirmesiyle (Yok vs. Var) çaprazlayan $2 \times 2$ faktöriyel bir deneysel tasarım formüle ediyoruz.

### 3.3 Metin Normalizasyonu ve Dilbilimsel Ön İşleme

Türkçe imla, harf boyutu dönüşümü standart yerel ayar bağımsız fonksiyonlarla gerçekleştirilemeyen belirgin grafemlere sahiptir. Özellikle Türkçe, noktalı $i$ ($i \leftrightarrow \dot{I}$) ile noktasız $\text{\i}$ ($\text{\i} \leftrightarrow I$) arasında ayrım yapar. Standart Python `str.lower()` fonksiyonu büyük $I$ harfini küçük $i$ ile eşleyerek sahte yazım hatalarına yol açar. WER ve CER hesaplaması öncesinde tüm değerlendirme boru hatlarımızda deterministik Türkçe metin normalizasyonu yordamını (`normalize_text_turkish`) zorunlu kılıyoruz. Normalizasyon mekanizması; tam Unicode büyük-küçük harf dönüşümü ($I \rightarrow \text{\i}$, $\dot{I} \rightarrow i$), şapkalı ünlü normalizasyonu ($\hat{a} \rightarrow a$, $\hat{\imath} \rightarrow i$, $\hat{u} \rightarrow u$), Türkçe fonemik karakterleri (ç, ğ, ı, ö, ş, ü) kesin biçimde korurken noktalama işaretlerinin ve sözcük dışı sembollerin temizlenmesi ve birbirini izleyen birden fazla boşluğun tek bir boşluğa indirgenmesi işlemlerini yürütür.

---

## 4 Deneysel Kurulum

Bu bölüm; deneylerde kullanılan konuşma derlemlerini, veri bölütlerini, eğitim hiperparametrelerini ve donanım altyapısını açıklamaktadır.

### 4.1 Derlemler ve Akustik Alanlar

**Tablo 1: Birincil ablasyon ve $3 \times 3$ üç-derlemli deneyler için veri kümesi bölüt ve akustik alan istatistikleri.**

| Derlem | Bölüt | İfade Sayısı | Saat | Örnekleme Hızı | Akustik Alan |
|:---|:---|:---:|:---:|:---:|:---|
| **ISSAI_TSC_218** [14] | Eğitim | 179.258 | 209.60 sa | 16 kHz | Yayınlar, Podcast, Okuma ve Doğal Konuşma |
| | Doğrulama | 3.428 | 4.26 sa | 16 kHz | Yayınlar, Podcast, Okuma ve Doğal Konuşma |
| | Test | 3.484 | 4.38 sa | 16 kHz | Yayınlar, Podcast, Okuma ve Doğal Konuşma |
| **CV-TR 27.0** [36] | Eğitim | 41.338 | 45.13 sa | 16 kHz (yeniden örn.) | Kitle Kaynaklı Okuma Konuşması (Mobil/PC Mik.) |
| | Doğrulama | 11.587 | 12.07 sa | 16 kHz (yeniden örn.) | Kitle Kaynaklı Okuma Konuşması (Mobil/PC Mik.) |
| | Test (Resmi) | 11.874 | 15.87 sa | 16 kHz (yeniden örn.) | Kitle Kaynaklı Okuma Konuşması (Mobil/PC Mik.) |
| **METU 1.0** [41] | Tam Derlem (Sıfır-Örnekli) | 4.769 (120 kon.) | 5.55 sa | 16 kHz | Ofis Mikrofonu Okuma Konuşması (LDC2006S33) |
| | Temiz Ayrık (94/12/12 kon.) | 3.734 / 476 / 480 | 4.33 / 0.55 / 0.58 sa | 16 kHz | Ofis Mikrofonu Okuma Konuşması (LDC2006S33) |

Deneysel kıyaslamalarımız, farklı akustik alanları kapsayan üç tamamlayıcı konuşma kaynağından oluşmaktadır (Tablo 1). Tüm 17 modelin birincil ablasyon eğitimi ve alan-içi değerlendirmesi için yayın medyası, podcast'ler, stüdyo diyalogları, sesli kitaplar ve okuma görevlerinden oluşan 218.2 saatlik ISSAI_TSC_218 derlemi [14] kullanılmıştır. Resmi bölütlemeye bağlı kalınmıştır: 179.258 eğitim ifadesi (209.60 sa), 3.428 doğrulama ifadesi (4.26 sa) ve 3.484 ayrılmış test ifadesi (4.38 sa).

Her üç alan genelinde hem sıfır-örnekli çapraz derlem genellemesini hem de derlem bazlı alan-içi aktarımı ölçmek amacıyla Mozilla Common Voice Türkçe (CV-TR, Derlem 27.0) [36] ve METU Türkçe Mikrofon Konuşması v 1.0 (LDC2006S33) [41] dahil edilmiştir. CV-TR için resmi bölüt (41.338 eğitim / 11.587 doğrulama / 11.874 test ifadesi, 16 kHz mono) kullanılmış; ISSAI ile eğitilen 17 ablasyon modeli CV-TR verisi görmeden 11.874 ifadeli test kümesinde sıfır-örnekli değerlendirilmiştir. METU 1.0 için eski ASCII Türkçe kodlaması (`C,G,I,O,S,U` → `ç,ğ,ı,ö,ş,ü`) standart UTF-8'e dönüştürülmüş; sıfır-örnekli testler 4.769 ifadenin tamamı (120 konuşmacı, ayrıca etiket kayması doğrulanan `s1054` ve `s1074` hariç 118 temiz konuşmacı) üzerinde, alan-içi METU 1.0 eğitimi ise 118 temiz konuşmacıdan konuşmacı-ayrık %80/%10/%10 bölütü (`seed=42`; 94 eğitim / 12 doğrulama / 12 test konuşmacısı; 3.734 / 476 / 480 kayıt) üzerinde gerçekleştirilmiştir.

### 4.2 Eğitim Protokolleri ve Donanım

Tüm birincil ISSAI_TSC_218 ablasyon deneyleri ve CV-TR alan-içi eğitimi, 94.97 GB Video Belleği (VRAM) içeren bir NVIDIA RTX PRO 6000 Blackwell Server Edition GPU üzerinde PyTorch (CUDA 13.0) ile tam 16-bit Brain Floating Point (BF16) hassasiyetinde (`load_in_4bit: False`, yığın boyutu 16, sıfır kuantalama ek yükü) gerçekleştirilmiştir. Düşük VRAM taşınabilirliğini doğrulamak için 4.33 saatlik alan-içi METU 1.0 deneyi, donanım-uyarlamalı 4-bit NF4 QLoRA + BF16 profilimizle 22 GB NVIDIA L4 GPU üzerinde eğitilmiştir (3.000 adım, 150 ısınma adımı, her 100 adımda doğrulama). Optimizasyonda PyTorch AdamW [37] (ağırlık bozulması $0.0$, gradyan kırpma normu $1.0$), $1 \times 10^{-4}$ öğrenme oranı ve 1.000 adımlık doğrusal ısınmanın ardından sabit öğrenme oranı çizelgeleyicisi (`get_warmup_constant_scheduler`) kullanılmış, tüm donanım katmanlarında etkin yığın boyutu 16'da tutulmuştur. Tüm 17 ISSAI_TSC_218 ablasyon konfigürasyonu 25.000 adımlık sabit optimizasyon bütçesiyle ($\approx 2.23$ epok) eğitilmiş; doğrulama kaybı her 500 adımda bir izlenmiş (kontrol noktaları her 1.000 adımda kaydedilmiştir), 10 değerlendirmelik (5.000 adım) erken durdurma sabrı uygulanmış ve en düşük doğrulama kaybını elde eden kontrol noktası 4 ışın genişlikli ışın araması ($B=4$) ile test edilmiştir.

Çıkarım ve derlemler arası değerlendirmeler, hem eğitim donanımında hem de standart hızlandırıcı ortamlarında (örn. 15.36 GB VRAM'li NVIDIA Tesla T4) 4 ışın genişliğinde ışın araması yürütülerek test edilmiştir. Değerlendirme metrikleri (WER ve CER), tek tip `normalize_text_turkish` işlemesini takiben dinamik programlama Levenshtein mesafesi ile hesaplanır.

---

## 5 Sonuçlar

Bu bölüm, 17 model konfigürasyonunun alan-içi ve alan-dışı doğruluğunu, hedefli ablasyon analizlerini ve tam $3 \times 3$ üç-derlemli aktarım matrisini sunmaktadır.

### 5.1 17 Model Konfigürasyonu Boyunca Ana Kıyaslama Değerlendirmesi

Tablo 2, incelenen 17 Türkçe konuşma-LLM konfigürasyonunun tamamının hem alan-içi ISSAI_TSC_218 test kümesi hem de alan-dışı CV-TR kıyaslaması üzerindeki ampirik değerlendirmesini sunmaktadır. Tablo 3'te, önerilen birleşik modelimizi (`t5-ng-ta-ctx-tail-aug-lora`) önceki Türkçe ASR literatüründeki temsili temel modeller ve güncel mimarilerle kıyaslamaktayız.

Bu sonuçlar önceki literatüre göre konumlandırıldığında iki metodolojik ayrım önemlidir. İlk olarak, harici son işlemciler olmaksızın akustikten akustiğe karşılaştırmada Görmez'in [16] bağımsız hibrit akustik modeli %11.50 WER ve %4.15 CER elde etmiştir. Önerilen birleşik modelimiz (`t5-ng-ta-ctx-tail-aug-lora`), ayrı akustik ve dil modelleme aşamalarına gerek kalmadan %11.43 WER ve %3.21 CER'e (karakter hatalarında 0.94 yüzdelik puan azalma) ulaşarak bu akustik tabanı geliştirmektedir. İkinci olarak Görmez, harici bir Zemberek $n$-gram morfolojik ayrıştırıcısı ekleyerek %8.40 WER elde etmiş olsa da, bu sonuç yalnızca ISSAI_TSC_218'in alan-içi dağılımında ölçülmüş ve alan-dışı verilerde sınanmamıştır. Ablasyon analizlerimizde gösterildiği gibi, ayrık sözlük yeniden puanlayıcıları akustik ve diyalektik kaymalar altında ciddi kırılganlık gösterir (CV-TR'de %16.99 WER'e yükselme). Buna karşılık nöral çok modlu LLM'imiz harici sözlük aramaları olmadan çalışarak görülmemiş CV-TR kıyaslamasında %12.75 sıfır-örnekli WER elde eder.

**Tablo 2: İncelenen 17 Türkçe konuşma-LLM konfigürasyonunun kapsamlı kıyaslama sonuçları (Bu Çalışma). Alan-içi ISSAI_TSC_218 (ayrılmış test bölütü, 3.484 ifade) ve sıfır-örnekli alan-dışı CV-TR (resmi test bölütü, 11.874 ifade) üzerinde değerlendirilmiştir.**

| No | Model Konfigürasyonu | Projektör Tipi | LLM Durumu | ISSAI Test (%) WER | ISSAI Test (%) CER | CV-TR (%) WER | CV-TR (%) CER |
|:---:|:---|:---|:---|:---:|:---:|:---:|:---:|
| *Keşifsel Modalite Hizalamaları ve Özel Dikkat Projektörleri (Dondurulmuş LLM):* | | | | | | | |
| 1 | `t0` (Lineer Taban Çizgisi [5]) | Lineer Projektör | Dondurulmuş | 13.22 | 3.88 | 14.87 | 4.08 |
| 2 | `t1-ta` | Zamansal Dikkat (TSN) | Dondurulmuş | 12.56 | 3.60 | – | – |
| 3 | `t1-sa` | Spektral Dikkat (SE) | Dondurulmuş | 13.19 | 3.80 | 15.00 | 4.00 |
| 4 | `t1-pa` | Fonem Dikkati (BLT-mot.) | Dondurulmuş | 13.05 | 3.67 | 15.30 | 3.73 |
| 5 | `t1-ma` | Morfem Dikkati (BPE-duyarlı) | Dondurulmuş | 13.28 | 3.83 | – | – |
| 6 | `t1-ng` | Akustik N-Gram Dikkati | Dondurulmuş | 12.49 | 3.68 | 14.33 | 3.76 |
| 7 | `t2-ng-ta` | NGram + Zamansal Dikkat | Dondurulmuş | 12.36 | 3.55 | 14.04 | 4.05 |
| 8 | `t3-ng-ta-ctx` | Çok Kollu Hibrit | Dondurulmuş | 12.27 | 3.46 | 14.10 | 3.50 |
| 9 | `t4-ng-ta-ctx-postcorr` (Son-İşleme Kontrolü) | Çok Kollu + Post-Corr [25] | Dondurulmuş | 13.60 | 3.50 | 16.99 | 4.99 |
| *Dalga Biçimi Ön İşleme ve Akustik Öznitelik Zenginleştirmeleri (Dondurulmuş LLM):* | | | | | | | |
| 10 | `t1-preprocess` | Lineer + Akustik Ön İşleme (DRC) | Dondurulmuş | 13.29 | 3.88 | – | – |
| 11 | `t1-feature-aug` | Lineer + Çevrimiçi FeatAug | Dondurulmuş | 13.17 | 3.77 | – | – |
| 12 | `t1-tail-aug` | Lineer + TailAug | Dondurulmuş | 13.17 | 3.76 | 14.56 | 3.89 |
| *Parametre Verimli LLM Uyarlaması ve Faktöriyel Ablasyon Matrisi (LoRA):* | | | | | | | |
| 13 | `t1-lora` | Lineer Projektör | LoRA | 11.78 | 3.40 | 13.27 | 3.32 |
| 14 | `t1-mlp-lora` | 2-Katmanlı MLP Projektör | LoRA | 11.99 | 3.35 | 13.41 | 3.29 |
| 15 | `t4-ng-ta-ctx-lora` | Çok Kollu Hibrit | LoRA | 11.53 | 3.25 | 13.16 | 3.37 |
| 16 | `t1-tail-aug-lora` | Lineer + TailAug | LoRA | 11.58 | 3.15 | 12.82 | 3.19 |
| *Önerilen Birleşik Mimari:* | | | | | | | |
| **17** | **`t5-ng-ta-ctx-tail-aug-lora`** | **Çok Kollu Hibrit** | **LoRA** | **11.43** | **3.21** | **12.75** | **3.17** |

*Not: “–” işareti, `t0`'a göre sınırlı/negatif alan-içi kazanım veya birleşik ardılı tarafından kapsanması (`t1-ta` → `t2-ng-ta`) nedeniyle CV-TR üzerinde değerlendirilmeyen konfigürasyonları gösterir.*

**Tablo 3: Önerilen birleşik modelin önceki literatürdeki temsili temel ve son teknoloji Türkçe ASR sistemleriyle ISSAI_TSC_218, CV-TR ve METU 1.0 üzerinde başarım karşılaştırması.**

| Model / Çalışma | Mimari Paradigma | ISSAI (%) WER | ISSAI (%) CER | CV-TR (%) WER | CV-TR (%) CER | METU 1.0 (%) WER | METU 1.0 (%) CER |
|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| Oyucu ve ark. (2026) — Whisper-v3 (Zero-Shot) [15] | Seq2Seq Transformer (Ön Eğitimli Whisper-v3, İnce Ayarsız) | 18.81* | 8.21* | 11.60 | 4.00 | – | – |
| Oyucu ve ark. (2026) — Whisper-v3 (PEFT INT8) [15] | Seq2Seq Transformer (Donuk Enc. + LoRA Dec.) | 14.89* | 3.96* | 9.30 | 2.00 | – | – |
| Görmez (2024) (LM Yok) [16] | Hibrit CNN-RNN-Tr. (Akustik Model) | 11.50 | 4.15 | – | – | 22.20† | 14.95† |
| Görmez (2024) (+ Zemberek LM) [16] | Hibrit + Zemberek Ayrıştırıcı [17] | 8.40 | 2.70 | – | – | 9.85† | 5.35† |
| **Bu Çalışma (`t5-birleşik`, ISSAI eğit.)** | **Konuşma-LLM (Çok Kollu Hibrit + LoRA)** | **11.43** | **3.21** | **12.75** | **3.17** | **15.52‡** | **3.31‡** |
| **Bu Çalışma (`t5-birleşik`, Alan-İçi)** | **Konuşma-LLM (Harici LM Yok)** | **11.43** | **3.21** | 13.41 | 3.81 | **8.38§** | **2.57§** |

*Not: \*Oyucu ve ark. [15], ISSAI_TSC_218 değerlendirmesini Görmez [16] ve bu çalışmanın kullandığı resmi 3.484 cümlelik test bölütü (4.38 sa) yerine ayrı bir 232 uzun-form dosya havuzu (2.82 sa, ortalama 43.7 sn/dosya, 30 sn kayan pencere) üzerinde yapmıştır; CV-TR sonuçları resmi sıfır-örnekli test bölütüne (11.869 kayıt) aittir. †Doğrudan METU 1.0 üzerinde eğitilerek alınan alan-içi denetimli değerlendirme. ‡Yalnızca ISSAI_TSC_218 ile eğitilen `t5` modelinin tam 4.769 METU 1.0 kaydı (120 konuşmacı) üzerindeki kesin sıfır-örnekli alan-dışı sonucu; orijinal LDC arşivinde birer cümlelik etiket kayması doğrulanan iki konuşmacı (`s1054`, `s1074`; 4.690 kayıt) çıkarıldığında hata **%14.46 WER / %2.29 CER**'e düşmektedir (yalnızca bitişik/ayrı yazım boşluk farkları ayrıştırıldığında **%11.70 WER**). §118 temiz konuşmacıdan konuşmacı-ayrık (12 hiç görülmemiş test konuşmacısı, 480 kayıt) harici dil modelsiz alan-içi METU 1.0 sonucu (%8.03 boşluk-düzeltilmiş WER; %66.9 birebir tam eşleşme).*

### 5.2 Ablasyon Analizi ve Mimari Çıkarımlar

#### Ablasyon 1: Projektör Topolojisi ve Tümevarımsal Eğilimler

SLAM-ASR'nin [5] temel iddiası, konuşma kodlayıcılarını LLM'lere bağlarken lineer bir projektörün yeterli çapraz-modal kapasite sağladığıdır. Tablo 2 ile gösterildiği ve Şekil 3'te görselleştirildiği gibi bu hipotez sondan eklemeli Türkçe'de başarısız olmaktadır. Temel lineer projektör (`t0`), %13.22 alan-içi WER ve %14.87 çapraz-alan WER verir. Doğrudan `t0` üzerine inşa edilen beş temel temsil ekseninin değerlendirilmesi net teşhis içgörüleri sunar: BLT motivasyonlu Fonem Dikkati (`t1-pa`), alan-içi WER'i %13.05'e (%3.67 CER) ve derlemler arası CV-TR CER'ini %3.73'e (`t0`'da %4.08) düşürürken CV-TR WER'inin hafifçe %15.30'a çıkması, fonetik prototip sabitlemesinin karakter düzeyinde akustik zemini keskinleştirdiğini ancak kelime düzeyinde çapraz-alan belirginleştirmesi için tek başına yeterli olmadığını gösterir. Ancak BPE telafili Morfem Dikkati (`t1-ma`, %13.28 WER) ve SE geçitlemeli Spektral Dikkat (`t1-sa`, %13.19 WER), temel çizgiye göre kayda değer bir gelişme sağlamaz. Analizler, Whisper'ın 32 dondurulmuş Transformer katmanı halihazırda zengin spektral özellikleri kodlarken 128 kısıtlanmamış morfolojik kategori yuvası veya 16 spektral alt-bant üzerinde çapraz dikkat kurmanın, açık zamansal-yapısal tümevarımsal eğilimler olmaksızın dondurulmuş bir LLM rejimi altında optimize edilmesi zor aşırı parametre serbestlik dereceleri getirdiğini göstermektedir.

Buna karşılık, TSN esinli Zamansal Dikkat (`t1-ta`) pencere içi akustik toplamayı ve dizi çapındaki bağımlılık modellemesini doğrudan geliştirerek alan-içi WER'i %12.56'ya (0.66 yüzdelik puan azalma) ve CER'i %3.60'a indirir. Benzer şekilde, çok dereceli akustik N-Gram evrişimleri ve yerel pencereli N-Gram öz-dikkati (`t1-ng`) yoluyla yerel eşseslenme modellemesinin dahil edilmesi, alan-içi WER'i %12.49'a (0.73 yüzdelik puan azalma) ve CV-TR WER'i %14.33'e (0.54 yüzdelik puan azalma) indirir. Bu iki en güçlü tek-eksenli mekanizmanın (akustik N-Gram eşseslenme evrişimleri [`t1-ng`] ve TSN tarzı parçalı zamansal dikkat [`t1-ta`]) hibrit `t2-ng-ta` mimarisinde birleştirilmesi, alan-içi WER'i %12.36'ya (%3.55 CER) ve CV-TR WER'i %14.04'e düşürür. Paralel BiGRU yinelemeli belleği, çift ölçekli bölünmüş-başlı MHSA ve artık atlama kolunu ekleyen tam 4 aşamalı çok kollu hibrit bağlam projektörüne (`t3-ng-ta-ctx`) geçmek, LLM ağırlıklarını değiştirmeden alan-içi WER'i %12.27'ye ve CER'i %3.46'ya (`t0`'a göre net 0.95 yüzdelik puan WER azalması) indirir. Bu bulgu, yoğun morfolojik çekime sahip dillerde akustik özniteliklerin LLM gömme uzayına girmeden önce yerel-küresel yinelemeli-dikkatli tümevarımsal eğilimlerle yapılandırılmasından fayda sağladığını göstermektedir.

![Şekil 3: ISSAI_TSC_218 üzerinde projektör topolojileri ve uyarlama rejimleri boyunca tanısal ilerleme. (a) Dondurulmuş LLM altında lineer taban çizgisi `t0` üzerine inşa edilen beş temel temsil ekseninin karşılaştırılması; birleştirme için seçilen iki belirleyici eksen olarak Akustik N-Gram (`t1-ng`) ve Zamansal Dikkat (`t1-ta`) öne çıkar. (b) `t0`'dan yalnızca projektör birleştirmeye (`t2-ng-ta`, `t3-ctx`) ve oradan LoRA uyarlamalı `t4-lora` ile birleşik `t5`'e kadar WER ve CER'in kümülatif izleği.](figures/fig_ablation_progression.png)

#### Ablasyon 2: Akustik Dalga Biçimi Şartlandırması ve Çevrimiçi Zenginleştirmeler

`t1-preprocess`, `t1-feature-aug` ve `t1-tail-aug` modelleri, ifade sonu enerji düşüşü ve ek yutulmasına karşı üç aşamalı ilerlememizi sistematik olarak değerlendirir. `t1-preprocess` içinde deterministik DRC ve başlangıç/kuyruk sessizlik tamponlaması %13.29 WER ve %3.88 CER elde eder; DRC düşük enerjili son heceleri yükseltse de eş zamanlı olarak arka plan gürültüsünü de artırır ve dilsel uyarlama olmaksızın lineer eşleme bu kazanımdan yararlanamaz. İfade çapında genel çevrimiçi zenginleştirmeye geçmek (`t1-feature-aug`: tekdüze hız değiştirme, kazanç değişimleri ve SpecAugment) mütevazı bir iyileşme sunar (%13.17 WER, %3.77 CER). Her ifadenin son %20–%35'inde $1.15\times$–$1.35\times$ kuyruk hızlandırmayı, $-3$ ila $-8\text{ dB}$ solunum enerjisi sönümlemesini ve yerel kuyruk maskelemesini simüle eden hedefe yönelik Kuyruk Zenginleştirmesi (`t1-tail-aug`) daha etkilidir: alan içinde %13.17 WER ve CV-TR üzerinde alan-dışı %14.56 WER (`t0`'a göre 0.31 yüzdelik puan iyileşme) elde ederek modeli gönüllü mikrofon kesilmelerine ve son ek sönümlemesine karşı güçlendirir.

#### Ablasyon 3: Parametre Verimli LLM Uyarlaması ve $2 \times 2$ Faktöriyel Ablasyon Matrisi

Mimari projektör geliştirmeleri transkripsiyonu önemli ölçüde iyileştirse de, dondurulmuş LLM'lere sahip modeller %12.2–%12.3 WER eşiği civarında belirgin bir performans platosuna ulaşır. LLM dikkat katmanları içinde LoRA'nın etkinleştirilmesi bu engeli aşar: `t1-lora` (Lineer Projektör + LLM LoRA) ISSAI WER'ini %11.78'e (`t0`'daki %13.22'den) düşürür.

$2 \times 2$ faktöriyel ablasyonumuz (Şekil 4b), genel doğrusal olmayan kapasite ile yapılandırılmış tümevarımsal eğilim arasında net bir ayrım ortaya koyar:
- **LoRA Altında Lineer vs. 2 Katmanlı MLP:** Model `t1-mlp-lora` (2 Katmanlı Doğrusal Olmayan MLP + LoRA) %11.99 WER ve %3.35 CER elde eder. 2 katmanlı MLP tekil lineer projektörün (`t1-lora`, %11.78 WER) hafifçe gerisinde kalır. Bu durum, genel ileri beslemeli doğrusal olmayan derinlik eklemenin, yararlı akustik öncüller sunmaksızın parametre fazlalığını ve aşırı uyum riskini artırdığını gösterir.
- **LoRA Altında Standart Projektörler vs. Çok Kollu Hibrit Bağlam:** Buna karşılık Çok Kollu Hibrit Bağlam Projektörünün LoRA ile birleştirilmesi (`t4-ng-ta-ctx-lora`), %11.53 WER ve %3.25 CER elde ederek hem `t1-lora`'yı (%11.78) hem de `t1-mlp-lora`'yı (%11.99) geride bırakır. Bu durum, projektör tümevarımsal eğilimi ile dil modeli uyarlamasının birbirini tamamladığını gösterir: çok kollu hibrit projektör sürekli akustik uzayı düzenlerken LoRA adaptörlerinin kapasitelerini üst düzey Türkçe morfosözdizimsel üretime ayırmasını sağlar.

![Şekil 4: Derlemler arası genelleme ve faktöriyel etkileşim analizleri. (a) Her iki kıyaslamada değerlendirilen 13 modelin alan-içi (ISSAI_TSC_218) ve sıfır-örnekli alan-dışı (CV-TR) WER (%) haritası; birleşik `t5` (%11.43, %12.75) tarafından tanımlanan LoRA Pareto sınırına karşılık ayrık son-düzeltme `t4-postcorr`'un (%13.60, %16.99) alan kayması bozulmasını gösterir. (b) LoRA altında Lineer ile Çok Kollu Hibrit Bağlam projektörlerini Kuyruk Zenginleştirmesi olmadan ve olarak karşılaştıran $2 \times 2$ faktöriyel etkileşim grafiği.](figures/fig_generalization_factorial.png)

#### Ablasyon 4: Kuyruk Zenginleştirmesi ve Ek Korunumu

Kuyruk Zenginleştirmesinin (Tail-Augmentation) etkisi en çok CER incelendiğinde belirgindir. Sondan eklemeli dillerde ek silinmesi veya mutasyonu, kökü sağlam bırakırken genellikle kelimenin sonundaki 1–3 karakteri değiştirir. `t1-lora` (%11.78 WER, %3.40 CER) ile `t1-tail-aug-lora` (%11.58 WER, %3.15 CER) karşılaştırıldığında, kuyruk zenginleştirmesinin sınır kesilmesini doğrudan hafifleterek CER'de 0.25 yüzdelik puan azalma sağladığı görülür. Gönüllü konuşmacıların ifade bitiminde mikrofon girişini sıklıkla kestiği kitle kaynaklı CV-TR kıyaslamasında `t1-tail-aug-lora`, standart LoRA'yı 0.45 yüzdelik puan geride bırakarak %12.82 WER elde eder. Birleşik `t5` modelinde bu, ISSAI_TSC_218'de %3.21 CER'in yanı sıra CV-TR üzerindeki en düşük CER'imizi (%3.17) sunar.

#### Ablasyon 5: Ayrık Sözlük Son-Düzeltmesi ve Uçtan Uca LLM Akıl Yürütmesi

Çok kollu hibrit akustik projektörü Arslan'ın [25] sözlük kılavuzlu çıktı son-düzeltme algoritmasıyla birleştiren `t4-ng-ta-ctx-postcorr` modelinin değerlendirilmesinden önemli bir metodolojik bulgu ortaya çıkmaktadır. ISSAI_TSC_218 üzerinde alan içinde `t4-postcorr`, düzeltilmemiş çok kollu hibrit modelin (`t3-ng-ta-ctx`, %12.27 WER) gerisinde kalarak %13.60 WER elde eder. Sürekli çok modlu projeksiyon ince fonetik geçişleri zaten yakaladığından, katı sözlük-mesafesi eşleştirmesi konuşma dili çekimlerinde ve özel isimlerde yanlış-pozitif değiştirmeler üretir. Daha dikkat çekici olarak, CV-TR üzerinde alan-dışı değerlendirildiğinde `t4-postcorr`, değerlendirilen tüm konfigürasyonlar arasındaki en yüksek hata oranına (%16.99 WER ve %4.99 CER) geriler (Şekil 4a). Hata analizi, ayrık dizi-mesafesi düzeltmesinin statik alan-içi sözlük dağılımlarına dayandığını göstermektedir. Alan-dışı sözcük dağılımları, çeşitli gönüllü telaffuzları, bölgesel aksanlar, alana özgü özel isimler ve görülmemiş morfolojik çekimlerle karşılaşıldığında deterministik sözlük filtresi, geçerli sözlük-dışı konuşma belirteçlerini sıklıkla uyumsuz alan-içi sözlük girişlerine dönüştürür. Bu olumsuz sonuç, ayrık sezgisel son işlemcilerin [25] ve kural tabanlı morfolojik denetleyicilerin [16, 17] akustik ve sözcüksel dağılım kaymaları altında kırılgan olduğunu göstermektedir. Buna karşılık, LLM omurgasının LoRA (`t5-ng-ta-ctx-tail-aug-lora`) yoluyla uçtan uca uyarlanması, sistemin nöral gizil uzay içinde bağlamsal anlamsal belirginleştirmeyi doğrudan gerçekleştirmesini sağlayarak tutarlı alan-dışı genelleme (%12.75 WER) elde eder.

### 5.3 Tam $3 \times 3$ Üç-Derlemli Alan-İçi ve Sıfır-Örnekli Değerlendirme

Veri ölçeği ve akustik çeşitliliğin hem alan-içi doğruluk hem de alan-dışı taşınabilirlik üzerindeki etkisini ölçmek amacıyla, önerilen birleşik mimari (`t5-ng-ta-ctx-tail-aug-lora`) üç Türkçe derlemin her biri üzerinde bağımsız olarak eğitilmiş ve her model tüm üç test kümesinde değerlendirilmiştir. Ayrı eğitimler ISSAI_TSC_218 (209.60 sa, RTX PRO 6000), CV-TR 27.0 (45.13 sa, RTX PRO 6000 üzerinde 15.000 adımda erken durdurma) ve konuşmacı-ayrık METU 1.0 (94 temiz konuşmacıdan 4.33 sa, NVIDIA L4 22 GB 4-bit NF4 + BF16 üzerinde 3.000 adım, 2.700. adımda 0.1575 en düşük doğrulama kaybı) üzerinde yürütülmüştür. CV 27.0'ın arşivlenmesinin ardından METU ile eğitilen modelin CV-TR üzerindeki çapraz-derlem testi, arşivli CV 27.0 resmi test manifestosundaki 11.874 dosya adının kümülatif CV 28.0 ses havuzuyla eşleştirilmesiyle 11.874 / 11.874 (%100.00, sıfır eksik) tam eşdeğerlikte yapılmıştır. Tam $3 \times 3$ matris Tablo 4'te raporlanmakta ve Şekil 5'te görselleştirilmektedir.

**Tablo 4: Birleşik `t5-ng-ta-ctx-tail-aug-lora` mimarisinin ISSAI_TSC_218, CV-TR 27.0 ve METU 1.0 üzerindeki tam $3 \times 3$ alan-içi ve sıfır-örnekli değerlendirme matrisi (WER / CER %).**

| Eğitim Derlemi (`t5`) | Eğitim Süresi | ISSAI Test (3.484) WER / CER | CV-TR 27.0 Test (11.874) WER / CER | METU 1.0 (Temiz / Alan-İçi) WER / CER | 3 Derlem Ort. (WER / CER) |
|:---|:---:|:---:|:---:|:---:|:---:|
| **ISSAI_TSC_218** | 209.60 sa | **11.43 / 3.21** *(Alan-İçi)* | **12.75 / 3.17*** *(ZS)* | 14.46 / **2.29** *(ZS; 15.52/3.31 ham)* | **12.88 / 2.89** |
| **CV-TR 27.0** | 45.13 sa | 21.69 / 8.78 *(ZS)* | 13.41 / 3.81 *(Alan-İçi)* | 17.42 / 3.18 *(ZS; 18.46/4.20 ham)* | 17.51 / 5.26 |
| **METU 1.0 (94 kon.)** | 4.33 sa | 41.11 / 21.97 *(ZS)* | 30.77 / 11.35 *(ZS)* | **8.38 / 2.57** *(Alan-İçi; 8.03 boşluk)* | 26.75 / 11.96 |

![Şekil 5: Birleşik t5-ng-ta-ctx-tail-aug-lora mimarisi için tam 3x3 üç-derlemli WER (%) ve CER (%) aktarım matrisleri.](figures/fig_tricorpus_matrix.png)

Bu tam üç-derlemli matristen dört temel ampirik bulgu ortaya çıkmaktadır:
1. **Harici Dil Modeli Olmadan Alan-İçi METU 1.0 Başarımı:** Yalnızca 4.33 saatlik konuşmacı-ayrık METU 1.0 verisiyle (94 konuşmacı) eğitilen `t5`, hiç görülmemiş 12 test konuşmacısında (480 kayıt) %8.38 WER ve %2.57 CER (%66.9 tam cümle eşleşmesi; %8.03 boşluk-düzeltilmiş WER) elde ederek Görmez'in [16] dil modelsiz alan-içi sonucunu (%22.20 / %14.95) 13.82 puan ve Zemberek LM destekli alan-içi sonucunu (%9.85 / %5.35) dahi harici dil modeli kullanmadan 1.47 puan WER ve 2.78 puan CER (bağıl %52.0 CER düşüşü) geride bırakmaktadır.
2. **Sıfır-Örnekli Ölçek, Dar Alan-İçi Eğitimi Geçiyor (CV-TR):** ISSAI ile eğitilen `t5`'in sıfır-örnekli CV-TR başarımı (%12.75 WER / %3.17 CER), doğrudan 45.13 saatlik CV-TR üzerinde alan-içi eğitilen özdeş `t5` modelinden (%13.41 WER / %3.81 CER) 0.66 puan WER ve 0.64 puan CER daha iyidir.
3. **Keskin Yönsel Genelleme Asimetrisi:** Büyük ve gürültülü derlemlerde eğitilen modeller temiz mikrofon konuşmasına iyi genellerken (ISSAI → METU: %14.46 / %2.29 CER; CV-TR → METU: %17.42 / %3.18 CER), yalnızca 4.33 saatlik temiz METU verisiyle eğitim CV-TR (%30.77 / %11.35) ve ISSAI (%41.11 / %21.97) üzerinde şiddetli alan kayması yaşamaktadır. Üç derlem ortalamasında ISSAI `t5` (%12.88 WER / %2.89 CER) en düşük hatayı vermektedir.
4. **METU 1.0 Sıfır-Örnekli Tanısal Etkenler:** Orijinal LDC arşivinde kayık etiketli 2 konuşmacı (`s1054`, `s1074`; 79 kayıt) hariç tutulduğunda ISSAI → METU CER'i %2.29'a (medyan WER %9.09; %56.91 sıfır-CER cümle) ve CV-TR → METU CER'i %3.18'e düşmekte; 2002 dönemi bitişik yazım boşluk farkları ayrıştırıldığında etkin sıfır-örnekli WER %11.70 (ISSAI → METU) ve %15.14 (CV-TR → METU) olmaktadır.

---

## 6 Tartışma

Bu bölüm, bulgularımızı önceki Türkçe ASR kıyaslamalarıyla karşılaştırmakta, hesaplama ve donanım dengelerini analiz etmekte ve temel kısıtlar ile gelecek yönelimleri özetlemektedir.

### 6.1 Önceki Kıyaslamalarla Karşılaştırmalı Analiz

Tablo 3'te özetlendiği ve Şekil 6'da görselleştirildiği gibi, Oyucu ve ark. [15], kodlayıcıyı dondururken Whisper-Large-v3'ün yalnızca kod çözücüsüne ince ayar yapmanın Türkçe ASR için en iyi dengeyi sağladığını ve ISSAI_TSC_218 üzerinde %14.89 WER elde ettiğini belirlemiştir. Temel konuşma-LLM modelimiz (`t0`, %13.22 WER), Oyucu ve ark.'nın en iyi konfigürasyonunu 1.67 yüzdelik puan, birleşik modelimiz (`t5`, %11.43 WER) ise 3.46 yüzdelik puan (%23.2 bağıl iyileşme; Tablo 3'te belirtildiği üzere Oyucu ve ark. 232 uzun-form dosyadan oluşan ayrı bir ISSAI havuzu üzerinde, bu çalışma ise resmi 3.484 cümlelik test bölütünde değerlendirme yapmıştır) geliştirmektedir. Bu durum temel hipotezimizi desteklemektedir: 99 ön eğitim dili arasında kapasite paylaşan Whisper kod çözücüsü, düşük kaynaklı ince ayar altında Türkçe morfosözdizimi için sınırlı bir parametre bütçesine sahiptir. Konuşma kod çözücüsünün 7.6B üretken bir LLM (Qwen2.5-7B-Instruct) ile değiştirilmesi çok daha güçlü dilsel öncüller sağlayarak transkripsiyon doğruluğunu artırır.

![Şekil 6: Temsili mimariler ve önceki Türkçe ASR kıyaslamaları genelinde alan-içi (ISSAI_TSC_218), sıfır-örnekli alan-dışı (CV-TR) ve METU 1.0 WER (%) karşılaştırması (Görmez METU 1.0 sütunları alan-içi eğitimi, `t5` METU 1.0 ise sıfır-örnekli testi gösterir: %15.52 ham / %14.46 temiz WER, %2.29 CER). Ayrık kural tabanlı sözlük son-düzeltmesi (`t4-postcorr`, kesikli kırmızı çerçeve) CV-TR'de %16.99 WER'e çökerken, önerilen bütünleşik mimarimiz (`t5`, altın çerçeve) harici sözlük olmadan dengeli üç-derlemli dayanıklılık sergiler.](figures/fig3_benchmark_results.png)

Hem Görmez [16] hem de Arslan [25], Türkçe ASR'deki akustik hataları düzeltmek için üst düzey dilbilimsel bilginin vazgeçilmezliğini vurgulamış, ancak her ikisi de dönemlerinin ayrık paradigmalarıyla sınırlı kalmıştır: Görmez harici bir $k$-gram Zemberek morfolojik ayrıştırıcısına dayanırken, Arslan statik sözlükler üzerinden kural tabanlı Normalize Levenshtein son-düzeltmesini formüle etmiştir. Şekil 6'da görselleştirildiği gibi, ham alan-içi metriklerin yüzeysel bir karşılaştırması Görmez'in Zemberek ile elde ettiği %8.40 WER'i bizim %11.43 WER'imizle yan yana koyabilir; ancak bu karşılaştırma iki kökten farklı mimari paradigmayı birbirine karıştırır.

İlk olarak, akustikten akustiğe eşdeğerlik açısından, harici dil yeniden puanlaması olmaksızın Görmez'in akustik ağı %11.50 WER ve %4.15 CER üretmiştir. Nöral mimarimiz, türevlenemeyen hiçbir sembolik bileşene dayanmaksızın üstün saf akustik-dilbilimsel hizalama (%11.43 WER ve %3.21 CER) kurmaktadır. İkinci olarak Zemberek'in yeniden puanlaması, yalnızca ISSAI_TSC_218'in kontrollü sözcük dağarcığına ve akustik dağılımına göre ayarlanmıştır. Kontrolsüz alan-dışı konuşmaya maruz kaldığında, ayrık sözlük hatları sözlük-dışı biçimler, özel isimler, bölgesel aksanlar ve görülmemiş morfolojik çekimler karşısında zorlanmaktadır. `t4-postcorr` değerlendirmemizin gösterdiği gibi (CV-TR'de %16.99 WER'e çökmüştür, Şekil 6), harici sözlüksel kısıtlamalar alan kayması altında yüke dönüşür. Üçüncü olarak, Görmez'in açıkça belirttiği gibi, yerel $n$-gram ve morfolojik denetleyiciler cümle düzeyinde anlamsal tutarlılığı değerlendiremez ve sıklıkla geçerli Türkçe kelimeler oluşturan ancak hiçbir anlamsal anlam taşımayan akustik hataları onaylar (örn. anlamsal olarak hedeflenen *“dinleyicileri aldık”* yerine *“dinde içleri aldık”* ifadesini onaylamak).

Çalışmamız bu temel zorluklara doğrudan yanıt vermektedir. Konuşma temel kodlayıcılarını üretken bir 7.6B LLM (Qwen2.5-7B-Instruct) ile birleştirerek mimarimiz akustik kod çözmeyi, morfolojik uyumu ve anlamsal belirginleştirmeyi gizil sürekli uzay içinde uçtan uca birlikte gerçekleştirir. Herhangi bir harici son işlemci, sözlük veya morfolojik arama olmaksızın ISSAI ile eğitilen birleşik `t5` modelimiz alan içinde %11.43 WER, sıfır-örnekli CV-TR'de %12.75 WER (%3.17 CER; 45.1 saatlik alan-içi CV-TR eğitimindeki %13.41'in dahi önünde) ve sıfır-örnekli METU 1.0'da %15.52 ham / %14.46 temiz WER (%2.29 CER) elde eder. Dahası yalnızca 4.33 saatlik konuşmacı-ayrık METU 1.0 üzerinde doğrudan alan-içi eğitildiğinde `t5`, %8.38 WER ve %2.57 CER ile Görmez'in Zemberek destekli alan-içi tabanını (%9.85 / %5.35) dahi harici kural olmadan geride bırakmaktadır.

### 6.2 Hesaplama Karmaşıklığı, Bellek Ayak İzi ve Donanım Maliyeti

Pratik ASR geliştirmenin kritik bir boyutu model kapasitesi, eğitim süresi ve donanım erişilebilirliği arasındaki dengede yatmaktadır. Tablo 5, temsili Türkçe ASR metodolojileri genelinde hesaplama profillerinin sistematik bir karşılaştırmasını sunmaktadır.

**Tablo 5: Türkçe ASR metodolojileri genelinde hesaplama karmaşıklığı, donanım gereksinimleri ve eğitim sürelerinin karşılaştırmalı analizi (TRUBA: Türkiye Ulusal Bilimsel e-Altyapısı).**

| Çalışma / Yaklaşım | Mimari Paradigma | Toplam Parametre | Eğitilebilir Parametre (%) | Donanım Platformu | Eğitim Bütçesi |
|:---|:---|:---:|:---:|:---|:---|
| Görmez (2024) [16] | Özel Hibrit (CNN-RNN-Tr.) + Zemberek | $\approx$50–80M | %100 (Sıfırdan) | TRUBA Süper Bilgisayar Ağı | 565–1.177 Epok (Günler) |
| Oyucu ve ark. (2026) [15] | Whisper-Large-v3 (Decoder LoRA + INT8) | 1.55B | $\approx$23M ($\approx$%1.5) | Tek RTX 3050 Ti (4GB) | 8–10 Saat |
| Tam Model İnce Ayarı | Whisper-Large-v3 / XLSR (Literatür Standardı) | 1.55B | %100 (1.55B) | Kurumsal GPU Kümesi | Birden Fazla Gün (A100) |
| Bu Çalışma (`t0` Taban Çizgisi) | Whisper-Large-v3 + Qwen2.5-7B (Lineer Projektör) | $\approx$8.28B | 22.94M (%0.28) | RTX PRO 6000 (95GB) | $\approx$6–8 Saat |
| Bu Çalışma (`t5` Önerilen Birleşik) | Whisper-Large-v3 + Qwen2.5-7B (Çok Kollu + LoRA) | $\approx$8.30B | 47.66M (%0.57) | RTX PRO 6000 (95GB) | $\approx$8–10 Saat |

Üç önemli mimari faktör, yaklaşımımızın yüksek hesaplama verimliliğini ve pratik uygulanabilirliğini açıklamaktadır.

İlk olarak, birincil ISSAI_TSC_218 ve CV-TR eğitimleri 94.97 GB yüksek bant genişlikli VRAM içeren bir NVIDIA RTX PRO 6000 Blackwell Server Edition GPU üzerinde tam BF16 hassasiyetinde gerçekleştirilmiştir. Bu bellek havuzu çoklu GPU dağıtık iletişim gecikmesini ortadan kaldırarak 8.30B bileşik modelin yalnızca 8 ila 10 saatte yakınsamasını sağlamıştır. Eş zamanlı olarak, önerilen birleşik modelimiz yalnızca 47.66M parametreyi (37.56M projektör + 10.09M LoRA; toplam ağırlıkların %0.57'si) güncellediğinden ve dondurulmuş ağırlıklar için donanım-uyarlamalı 4-bit NF4 çift kuantalamayı desteklediğinden (22 GB NVIDIA L4 üzerindeki alan-içi METU 1.0 eğitimimizin de gösterdiği gibi), düşük kaynaklı eğitim ve çıkarım 95 GB donanımdan bağımsızdır: değerlendirme ve çıkarım hafif GPU'larda (örn. NVIDIA Tesla T4 / L4) tüm CV-TR test kümesi için $\approx$6–7 dakikada güvenilir biçimde çalışır.

İkinci olarak, standart Whisper akustik çerçeveleri 50 Hz'de üretilir. Ardışık $k = 5$ çerçevenin parçalı zamansal dikkat alt-örneklemesiyle gruplanmasıyla LLM'e beslenen dizi uzunluğu 10 Hz'e sıkıştırılır. Öz-dikkat karmaşıklığı dizi uzunluğuyla karesel olarak ölçeklendiğinden ($\mathcal{O}(N^2)$), bu 5 katlık zamansal alt-örnekleme, 28 katmanlı LLM içindeki dikkat hesaplama yükünü yaklaşık 25 kat azaltarak adım başına gecikmeyi ve bellek ek yükünü büyük ölçüde düşürür.

Üçüncü olarak Görmez [16], sıfırdan bir akustik model eğitmek için TRUBA süper bilgisayar ağında yüzlerce epoka ve 250 Bayesyen optimizasyon denemesine güvenirken, transfer öğrenimi hattımız tek bir GPU'da sadece 8 ila 10 saat içinde yakınsamaya ulaşır. Ayrıca değerlendirme sırasında modelimiz, CV-TR test setini 4 ışın genişliği ile GPU üzerinde yaklaşık 6 ila 7 dakikada transkribe ederek hızlı araştırma iterasyonu ve ölçeklenebilir gerçek dünya dağıtımı için uygunluğunun altını çizmektedir.

Son olarak, bulgularımız tamamen dondurulmuş LLM ile LoRA uyarlamalı dağıtım rejimleri arasındaki pratik dengeyi netleştirmektedir. LLM'nin tek bir ağırlığına dahi dokunmadan *yalnızca* projektör eğitildiğinde dahi, 4 aşamalı çok kollu hibrit projektörümüz (`t3-ng-ta-ctx`, %12.27 WER), kod çözücüsü ince ayarlanmış Whisper-Large-v3'ü (%14.89 WER) 2.62 yüzde puan geride bırakarak çok görevli LLM sunum altyapıları için sıfır unutmalı, tak-çalıştır bir çözüm sunmaktadır. Buna karşılık en yüksek transkripsiyon doğruluğunun önceliklendirildiği senaryolarda, parametre verimli LoRA adaptörleri ve Kuyruk Zenginleştirmesi (`t5`, toplam ağırlıkların %0.57'sini güncelleyerek) ihmal edilebilir bir ek maliyetle alan içinde %0.84, derlemler arasında ise %1.35 mutlak WER düşüşü (%11.43 ISSAI, %12.75 CV-TR) sağlamaktadır.

### 6.3 Kısıtlar ve Gelecek Çalışma Yönelimleri

Ampirik çalışmamız Türkçe Konuşma-LLM sistemleri için güçlü alan-içi ve üç-derlemli genelleme ortaya koymakla birlikte, altı somut metodolojik kısıt gelecek araştırma gündemimizi doğrudan şekillendirmektedir:

1. **Dondurulmuş Akustik Kodlayıcı ve Çok-Derlemli Karma Eğitim:** 17 ablasyon deneyinin ve $3 \times 3$ aktarım matrisinin tamamında Whisper-Large-v3 kodlayıcısı kesin biçimde dondurulmuş ve her model tek bir derlem üzerinde yalıtılmış olarak eğitilmiştir. ISSAI ile eğitilen `t5`, ISSAI_TSC_218 üzerinde ince ayarlı Whisper-Large-v3'ü açık farkla geçse de (%11.43 vs. %14.89 WER), Oyucu ve ark.'nın [15] kod çözücü uyarlaması temiz okuma CV-TR konuşmasında avantajını korumaktadır (%9.30 vs. %12.75 WER). Gelecek çalışmalarda, Whisper'ın üst katmanlarında seçici akustik kodlayıcı uyarlaması (kısmi LoRA) ile ISSAI_TSC_218, CV-TR ve METU 1.0'ı birleştiren dengeli çok-derlemli karma eğitim araştırılacaktır.
2. **Bileşen Düzeyinde Ayrıştırma ve Uyarlamalı Kuyruk Zenginleştirmesi:** `t1-tail-aug` ve `t5` modellerinde üç sınır pertürbasyonu (kuyruk hızlandırma, doğrusal enerji sönümleme ve kuyruk spektrogram maskelemesi) sabit son %20–%35 penceresinde bileşik olarak uygulanmıştır. Her bir pertürbasyonun tekil katkısını ölçmek için sistematik tekil çıkarma (*leave-one-out*) ablasyonu gereklidir. Ayrıca Türkçe derlemlerde cümle ve kelime uzunluğuna bağlı ifade sonu enerji düşüşü ve hece hızlanmasının nicel ölçülmesi, sabit kuyruk oranları yerine bürünsel ve uzunluk-uyarlamalı sınır artırmasını mümkün kılacaktır.
3. **Gerçek Dünya Akustik Çeşitliliği, Bölgesel Ağızlar ve Halüsinasyon Denetimi:** $3 \times 3$ matrisimiz üç bağımsız derlemi kapsasa da ISSAI_TSC_218, CV-TR ve METU 1.0 ağırlıklı olarak görece kontrollü yayın, stüdyo veya gönüllü okuma ortamlarında kaydedilmiş standart İstanbul Türkçesinden oluşmaktadır. Uzak mikrofonlu spontane sohbetler, çakışan çoklu konuşmacılar, bölgesel Anadolu ağızları ve Türkçe–İngilizce kod değiştirme üzerindeki başarım henüz ölçülmemiştir. Ek olarak üretken Konuşma-LLM kod çözücüleri sessiz veya konuşma dışı aralıklarda akıcı ancak akustik karşılığı olmayan metinler (halüsinasyon) üretebilmektedir; gelecek değerlendirmelerde gürültülü ve ağız-katmanlı kıyaslamaların yanı sıra Ses Etkinliği Algılama (VAD) destekli halüsinasyon denetimleri yapılacaktır.
4. **Çoklu Tohum İstatistiksel Kararlılığı ve Alternatif Omurga Mimarileri:** 25.000 adımlık 17 adet 8.30B modelin ve $3 \times 3$ matrisin eğitimi yüksek hesaplama bütçesi gerektirdiğinden, her konfigürasyon tek bir sabit rastgele tohum ve tek bir omurga çifti (Whisper-Large-v3 + Qwen2.5-7B-Instruct) üzerinde değerlendirilmiştir. Gelecek çalışmalarda çoklu tohum varyansı, dosya düzeyinde eşleştirilmiş *bootstrap* güven aralıkları ve kendi kendini denetleyen kodlayıcılar (WavLM, HuBERT, MMS) ile kompakt veya Türkçe-odaklı LLM'ler (1.5B–3B ölçeği) arasında sistematik taşınabilirlik sınanacaktır.
5. **Eğitim Sonrası Sıkıştırma, Gerçek Zamanlı CPU Dağıtımı ve Akış Çıkarımı:** `t5`, 11.874 kayıtlık CV-TR test kümesini tek GPU'da 6–7 dakikada çözebilse de 8.30B boyutu henüz CTranslate2 INT8 Whisper-Large-v3'ün [15] tüketici CPU'sundaki gerçek zamanlı faktörüne ($\text{RTF} = 0.6\text{--}0.8$) ulaşmamakta ve Whisper'ın 30 saniyelik tamponlaması çıkarımı çevrimdışı tam-ifade çözümüyle sınırlamaktadır. Daha küçük LLM kod çözücülerine bilgi damıtma, eğitim sonrası kuantalama (INT8 / GPTQ / AWQ) ile CPU RTF kıyaslaması ve düşük gecikmeli parçalı akış (streaming) dikkati uç dağıtım açığını kapatacaktır.
6. **Sondan Eklemeli Dil Aileleri Genelinde Çapraz Dilsel Genelleme:** Son olarak, 4 aşamalı çok kollu hibrit projektör ve İfade-Sonu Kuyruk Zenginleştirmesi yaklaşımının akraba Türk dillerine (Azerbaycan Türkçesi, Özbekçe, Kazakça) ve daha geniş sondan eklemeli dillere (Fince, Macarca, Korece) benzer kazanımlarla aktarılıp aktarılmadığı sınanacaktır.

---

## 7 Sonuç

Bu makalede, morfolojik olarak zengin, sondan eklemeli diller için LLM tabanlı konuşma tanımanın minimalist lineer hizalama paradigmasını sorguladık ve genişlettik. Kıyaslama noktamız olarak Türkçe'yi kullanarak ISSAI_TSC_218 üzerinde 17 model konfigürasyonu ve ISSAI_TSC_218, CV-TR 27.0 ile METU 1.0 genelinde tam bir $3 \times 3$ alan-içi ve sıfır-örnekli çapraz derlem değerlendirmesi gerçekleştirdik.

Bulgularımız konuşma topluluğu için dört temel sonuç ortaya koymaktadır. İlk olarak, lineer projektörler sondan eklemeli konuşma için yetersizdir: çok dereceli akustik N-gram evrişimleri, parçalı zamansal dikkat alt-örneklemesi, çift yönlü yinelemeli bellek ve bölünmüş başlı yerel-küresel dikkati birleştiren 4 aşamalı çok kollu hibrit projektörler, herhangi bir LLM ağırlığını güncellemeden hata oranlarını lineer taban çizgilerine göre yaklaşık 1 yüzdelik puan azaltır. İkinci olarak, Kuyruk Zenginleştirmesi (Tail-Augmentation) gibi sınır duyarlı düzenlemeler, ifade sonu ek kesilmesini hafifleterek CV-TR üzerindeki en düşük CER'imizi (%3.17) ve daha yüksek ek doğruluğunu sağlar. Üçüncü olarak, konuşma temel kodlayıcılarının parametre verimli üretken LLM uyarlaması ile birleştirilmesi harici sözlük olmadan güçlü üç-derlemli genelleme sunarak ISSAI_TSC_218'de %11.43 alan-içi WER (%3.21 CER), CV-TR'de %12.75 sıfır-örnekli WER (%3.17 CER; 45.1 saatlik alan-içi CV-TR eğitimindeki %13.41'in önünde) ve METU 1.0'da %14.46 temiz sıfır-örnekli WER (%2.29 CER; üç derlem ortalaması %12.88 WER / %2.89 CER) sağlamaktadır. Dördüncü olarak, konuşmacı-ayrık METU 1.0 (4.33 saat) üzerinde alan-içi eğitilen `t5`, harici dil modeli olmaksızın %8.38 WER ve %2.57 CER elde ederek Zemberek destekli hibrit tabanları (%9.85 / %5.35) aşmakta; tam $3 \times 3$ matris ise alan-dışı taşınabilirlik için geniş ve akustik olarak çeşitli eğitim verisinin vazgeçilmez olduğunu göstermektedir. Bu durum, üretken LLM'lerle hizalanmış konuşma temel kodlayıcılarının dünya çapında düşük kaynaklı ve morfolojik olarak karmaşık diller için sağlam, genellenebilir bir temel sağladığını doğrulamaktadır.

Bölüm 6.3'te tanımlanan kısıtlardan doğrudan hareketle gelecek çalışmalarımız; çok-derlemli karma eğitimle birlikte üst katman seçici kodlayıcı uyarlamasına, İfade-Sonu Kuyruk Zenginleştirmesinin bileşen bazlı ve uzunluk-uyarlamalı iyileştirmelerine, VAD destekli halüsinasyon ve bölgesel ağız dayanıklılık denetimine, gerçek zamanlı CPU ve akış dağıtımı için kompakt LLM omurgalarında çoklu tohum istatistiksel değerlendirmesine ve Türk ile Ural-Altay sondan eklemeli dillerinde çapraz dilsel doğrulamaya odaklanacaktır.

---

## Üretken Yapay Zekâ ve Yapay Zekâ Destekli Teknolojiler Beyanı

Bu çalışmadaki tüm deneysel tasarım, model geliştirme, eğitim, değerlendirme ve bilimsel çıkarımlar tamamen yazarlara aittir. Üretken yapay zekâ araçları, makale hazırlık sürecinde yalnızca İngilizce dil düzenlemesi, biçimlendirme ve LaTeX dizgi desteği amacıyla kullanılmıştır; yazarlar ortaya çıkan metnin tamamını inceleyip doğrulamış olup yayının içeriğine ilişkin tüm sorumluluğu üstlenmektedir.

---

## Kaynakça

[1] A. Graves, S. Fernández, F. Gomez, and J. Schmidhuber, “Connectionist temporal classification: labelling unsegmented sequence data with recurrent neural networks,” in *Proceedings of the 23rd International Conference on Machine Learning (ICML)*, 2006, pp. 369–376.

[2] W. Chan, N. Jaitly, Q. Le, and O. Vinyals, “Listen, attend and spell: A neural network for large vocabulary conversational speech recognition,” in *IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)*, 2016, pp. 4960–4964.

[3] A. Gulati, J. Qin, C.-C. Chiu, N. Parmar, Y. Zhang, J. Yu, W. Han, S. Wang, Z. Zhang, and Y. Wu, “Conformer: Convolution-augmented transformer for speech recognition,” in *Proceedings of Interspeech 2020*, 2020, pp. 5036–5040.

[4] A. Radford, J. W. Kim, T. Xu, G. Brockman, C. McLeavey, and I. Sutskever, “Robust speech recognition via large-scale weak supervision,” in *Proceedings of the 40th International Conference on Machine Learning (ICML)*, 2023, pp. 28 492–28 518.

[5] Z. Ma, G. Yang, Y. Yang, Z. Gao, J. Wang, Z. Du, F. Yu, Q. Chen, S. Zheng, S. Zhang, and X. Chen, “An embarrassingly simple approach for llm with strong asr capacity,” *arXiv preprint arXiv:2402.08846*, 2024.

[6] C. Tang, W. Yu, G. Sun, X. Chen, T. Tan, W. Li, L. Lu, Z. Ma, and C. Zhang, “SALMONN: Towards generic hearing abilities for large language models,” in *International Conference on Learning Representations (ICLR)*, 2024.

[7] Y. Chu, J. Xu, X. Zhou, Q. Yang, S. Zhang, Z. Yan, C. Zhou, and J. Zhou, “Qwen-audio: Advancing universal audio understanding via unified large-scale audio-language models,” *arXiv preprint arXiv:2311.07919*, 2023.

[8] P. K. Rubenstein, C. Asawaroengchai, D. D. Nguyen, A. Bapna, Z. Borsos, F. de Chaumont Quitry, P. Chen, D. El Badawy, W. Han, E. Kharitonov *et al.*, “AudioPaLM: A large language model that can speak and listen,” *arXiv preprint arXiv:2306.12925*, 2023.

[9] Y. Fathullah, C. Wu, E. Lakomkin, J. Jia, Y. Shangguan, K. Li, J. Guo, W. Xiong, J. Mahadeokar, O. Kalinli *et al.*, “Prompting large language models with speech recognition abilities,” in *IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)*, 2024, pp. 13 351–13 355.

[10] V. Panayotov, G. Chen, D. Povey, and S. Khudanpur, “LibriSpeech: An ASR corpus based on public domain audio books,” in *IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)*, 2015, pp. 5206–5210.

[11] K. Oflazer, “Two-level description of turkish morphology,” *Literary and Linguistic Computing*, vol. 9, no. 2, pp. 137–148, 1994.

[12] R. Sennrich, B. Haddow, and A. Birch, “Neural machine translation of rare words with subword units,” in *Proceedings of the 54th Annual Meeting of the Association for Computational Linguistics (ACL)*, 2016, pp. 1715–1725.

[13] T. Kudo and J. Richardson, “SentencePiece: A simple and language independent subword alternative for neural text processing,” in *Proceedings of the 2018 Conference on Empirical Methods in Natural Language Processing (EMNLP): System Demonstrations*, 2018, pp. 66–71.

[14] S. Mussakhojayeva, K. Dauletbek, R. Yeshpanov, and H. A. Varol, “Multilingual speech recognition for turkic languages,” *Information*, vol. 14, no. 2, p. 74, 2023.

[15] S. Oyucu, B. Arslan, C. Kocak, and S. Sagiroglu, “Optimizing whisper models for turkish automatic speech recognition: A comprehensive study on parameter-efficient fine-tuning and model compression,” *Engineering Science and Technology, an International Journal*, vol. 83, p. 102505, 2026.

[16] Y. Görmez, “Customized deep learning based turkish automatic speech recognition system supported by language model,” *PeerJ Computer Science*, vol. 10, p. e1981, 2024.

[17] A. A. Akın and M. D. Akın, “Zemberek, an open source NLP framework for Turkic languages,” *Elektrik Mühendisliği*, no. 431, pp. 38–44, 2007.

[18] A. Baevski, Y. Zhou, A. Mohamed, and M. Auli, “wav2vec 2.0: A framework for self-supervised learning of speech representations,” in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 33, 2020, pp. 12 449–12 460.

[19] A. Conneau, A. Baevski, R. Collobert, A. Mohamed, and M. Auli, “Unsupervised cross-lingual representation learning for speech recognition,” in *Proceedings of Interspeech 2021*, 2021, pp. 2426–2430.

[20] W.-N. Hsu, B. Bolte, Y.-H. H. Tsai, K. Lakhotia, R. Salakhutdinov, and A. Mohamed, “HuBERT: Self-supervised speech representation learning by masked prediction of hidden units,” *IEEE/ACM Transactions on Audio, Speech, and Language Processing*, vol. 29, pp. 3451–3460, 2021.

[21] S. Chen, C. Wang, Z. Chen, Y. Wu, S. Liu, Z. Chen, J. Li, N. Kanda, T. Yoshioka, X. Xiao *et al.*, “WavLM: Large-scale self-supervised pre-training for full stack speech processing,” *IEEE Journal of Selected Topics in Signal Processing*, vol. 16, no. 6, pp. 1505–1518, 2022.

[22] H. Touvron, L. Martin, K. Stone, P. Albert, A. Almahairi, Y. Babaei, N. Bashlykov, S. Batra, P. Bhargava, S. Bhosale *et al.*, “Llama 2: Open foundation and fine-tuned chat models,” *arXiv preprint arXiv:2307.09288*, 2023.

[23] A. Dubey, A. Jauhri, A. Pandey, A. Kadian, A. Al-Dahle, A. Letman, A. Mathur, A. Schelten, A. Yang, A. Fan *et al.*, “The llama 3 herd of models,” *arXiv preprint arXiv:2407.21783*, 2024.

[24] D. Zhang, S. Li, X. Zhang, J. Zhan, P. Wang, Y. Zhou, and X. Qiu, “SpeechGPT: Empowering large language models with intrinsic cross-modal conversational abilities,” *arXiv preprint arXiv:2305.11000*, 2023.

[25] R. S. Arslan, “Türkçe konuşma tanıma sistemlerinde çıktı düzeltme yöntemleri,” Ph.D. dissertation, Gazi Üniversitesi, Fen Bilimleri Enstitüsü, Ankara, Türkiye, 2020.

[26] N. Houlsby, A. Giurgiu, S. Jastrzebski, B. Morrone, Q. De Laroussilhe, A. Gesmundo, M. Attariyan, and S. Gelly, “Parameter-efficient transfer learning for NLP,” in *Proceedings of the 36th International Conference on Machine Learning (ICML)*, 2019, pp. 2790–2799.

[27] E. J. Hu, Y. Shen, P. Wallis, Z. Allen-Zhu, Y. Li, S. Wang, L. Wang, and W. Chen, “Lora: Low-rank adaptation of large language models,” in *International Conference on Learning Representations (ICLR)*, 2022.

[28] H. Polat, A. K. Turan, C. Koçak, and H. B. Ulaş, “Implementation of a whisper architecture-based turkish automatic speech recognition (asr) system and evaluation of the effect of fine-tuning with a low-rank adaptation (lora) adapter on its performance,” *Electronics*, vol. 13, no. 21, p. 4227, 2024.

[29] D. E. Taşar, K. Koruyan, and C. Çılgın, “Transformer-based turkish automatic speech recognition,” *Acta Infologica*, vol. 8, no. 1, pp. 1–10, 2024.

[30] F. Chollet, “Xception: Deep learning with depthwise separable convolutions,” in *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 2017, pp. 1251–1258.

[31] Y. N. Dauphin, A. Fan, M. Auli, and D. Grangier, “Language modeling with gated convolutional networks,” in *Proceedings of the 34th International Conference on Machine Learning (ICML)*, 2017, pp. 933–941.

[32] S. Kriman, S. Beliaev, B. Ginsburg, J. Huang, O. Kuchaiev, V. Lavrukhin, R. Leary, J. Li, and Y. Zhang, “Quartznet: Deep automatic speech recognition with 1d time-channel separable convolutions,” in *IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)*, 2020, pp. 6124–6128.

[33] D. S. Park, W. Chan, Y. Zhang, C.-C. Chiu, B. Zoph, E. D. Cubuk, and Q. V. Le, “SpecAugment: A simple data augmentation method for automatic speech recognition,” in *Proceedings of Interspeech 2019*, 2019, pp. 2613–2617.

[34] A. Vaswani, N. Shazeer, N. Parmar, J. Uszkoreit, L. Jones, A. N. Gomez, Ł. Kaiser, and I. Polosukhin, “Attention is all you need,” *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 30, 2017.

[35] T. Dettmers, A. Pagnoni, A. Holtzman, and L. Zettlemoyer, “Qlora: Efficient finetuning of quantized llms,” *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 36, 2023.

[36] R. Ardila, M. Branson, K. Davis, M. Henretty, M. Kohler, J. Meyer, R. Morais, L. Saunders, F. M. Tyers, and G. Weber, “Common Voice: A massively-multilingual speech corpus,” in *Proceedings of the Twelfth Language Resources and Evaluation Conference (LREC)*, 2020, pp. 4218–4222.

[37] I. Loshchilov and F. Hutter, “Decoupled weight decay regularization,” in *International Conference on Learning Representations (ICLR)*, 2019.

[38] L. Wang, Y. Xiong, Z. Wang, Y. Qiao, D. Lin, X. Tang, and L. Van Gool, “Temporal segment networks: Towards good practices for deep action recognition,” in *European Conference on Computer Vision (ECCV)*, 2016, pp. 20–36.

[39] J. Hu, L. Shen, and G. Sun, “Squeeze-and-excitation networks,” in *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 2018, pp. 7132–7141.

[40] A. Pagnoni, R. Pasunuru, P. Rodriguez, J. Nguyen, B. Muller, M. Li, C. Zhou, L. Yu, J. Weston, L. Zettlemoyer, G. Ghosh, M. Lewis, A. Holtzman, and S. Iyer, “Byte latent transformer: Patches scale better than tokens,” *arXiv preprint arXiv:2412.09871*, 2024.

[41] Ö. Salor, B. Pellom, T. Çiloğlu, K. Hacıoğlu, and M. Demirekler, “On developing new text and audio corpora and speech recognition tools for the Turkish language,” in *Proceedings of the 7th International Conference on Spoken Language Processing (ICSLP)*, Denver, CO, USA, 2002, pp. 349–352.

[42] H. Strik and L. Boves, “Downtrend in $F_0$ and $P_{sb}$,” *Journal of Phonetics*, vol. 23, no. 1–2, pp. 203–220, 1995.

[43] J. Slifka, “Some physiological correlates to regular and irregular phonation at the end of an utterance,” *Journal of Voice*, vol. 20, no. 2, pp. 171–186, 2006.

[44] C. İpek, “Phonetic realization of focus with no on-focus pitch range expansion in Turkish,” in *Proceedings of the 17th International Congress of Phonetic Sciences (ICPhS XVII)*, Hong Kong, 2011, pp. 140–143.

[45] S. Jannedy, “Gestural phasing as an explanation for vowel devoicing in Turkish,” *Ohio State University Working Papers in Linguistics*, vol. 45, pp. 56–84, 1995.

[46] B. Lindblom, “Explaining phonetic variation: A sketch of the H&H theory,” in *Speech Production and Speech Modelling*, W. J. Hardcastle and A. Marchal, Eds. Dordrecht: Kluwer Academic Publishers, 1990, pp. 403–439.

[47] M. Ernestus and N. Warner, “An introduction to reduced pronunciation variants,” *Journal of Phonetics*, vol. 39, no. 3, pp. 253–260, 2011.

[48] E. Fosler-Lussier and N. Morgan, “Effects of speaking rate and word frequency on pronunciations in conversational speech,” *Speech Communication*, vol. 29, no. 2–4, pp. 137–158, 1999.

[49] T. Ko, V. Peddinti, D. Povey, and S. Khudanpur, “Audio augmentation for speech recognition,” in *Proceedings of Interspeech 2015*, Dresden, Germany, 2015, pp. 3586–3589.

[50] Qwen Team, A. Yang, B. Yang, B. Zhang, B. Hui, B. Zheng, B. Yu, et al., “Qwen2.5 Technical Report,” *arXiv preprint arXiv:2412.15115*, 2024.
