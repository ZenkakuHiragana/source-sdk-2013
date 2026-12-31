# VNAV — GMod用のNAVをBSPから生成する独立コンパイラ（試作）

ゲーム本体・ゲームDLL・既存NAVを使わず、VBSP v20からNAV v16 / subversion 0を生成する。
衝突ありの静的プロップには別途ゲームのモデルが必要。**既存ファイルは上書きしない。**
まずゲームの maps とは別の場所に出力し、Botの移動に使う前に意図した経路と障害物を確認すること。
SDK モードで作った NAV は GMod の隔離環境で読み込みを確認した。通路では NextBot が標準の経路追従で8面を通過した。ハシゴは Bot 側の対応も必要（下記）。すべてのマップ・Bot の互換性を保証するものではない。

## 最初の1枚

Windows x64 の SDK ビルドなら **実行は vnav.exe だけ**。比較用の vnav_ref.exe を起動する必要はない。
次は手元の作業領域で新しい `build\construct-sdk.nav` を作る例。ビルド済みなら `call` の行は不要。この例は動く扉などを省く静的シーン限定。

```bat
cd /d "F:\codes\source-sdk-2013\.pi\work\vnav"
call build.cmd sdk
set "GM=F:\Games\steamapps\common\GarrysMod\garrysmod"
build\vnav.exe --sdk --static-scene --full-spots -threads 4 -game "%GM%" gm_construct build\construct-sdk.nav
```

- `--sdk` は SDK の接続・結合・分割・補正と高速なサンプリング・可視性を使う。`--full-spots` はこのモードでも高速な遭遇・狙撃解析を追加する。起点の指定がなければ最初のスポーンを使う。検証済みハシゴの両端も SDK が探索する。
- 広い孤立地形を追加したいときは `--auto-seeds`。手で指定したいときは代わりに `--seed X Y Z` を繰り返す。SDK モードは明示した印が既訪問ならそれ以降の処理を打ち切る場合があり、未処理数を警告する。自動モードは最初の探索後に、接地済みで未訪問の追加候補を一つずつ試す。これは独自拡張。
- `--sdk` を省くと従来の独立メッシュ実装。`--walk-stairs` はこちら専用。生成する面と到達範囲は両実装で異なる。
- 実際に使う際のファイル名は `maps/マップ名.nav`。既存ファイルの有無と退避先を確認し、別環境で読み込みと経路を試す。**出力先を明示すること。** BSP のパスを入力して出力先を省くと、ゲームの maps 配下でも BSP と同じ場所に書き出す。

## 実行例（Windows、cmd.exe）

```bat
set "WORK=F:\codes\source-sdk-2013\.pi\work\vnav"
set "GM=F:\Games\steamapps\common\GarrysMod\garrysmod"
set "TF=F:\Games\steamapps\common\Team Fortress 2\tf\tf2_misc_dir.vpk"
cd /d "%WORK%"
build\vnav.exe reference\corridor\corridor.bsp build\preview.nav
build\vnav.exe -game "%GM%" --auto-seeds gm_flatgrass build\grass.nav
build\vnav.exe -game "%GM%" --static-scene --auto-seeds --full-spots gm_construct build\construct.nav
build\vnav.exe -game "%GM%" --vpk "%TF%" prop build\bridge.nav
```

同じ名前を再利用する際は自分で作った試験出力であることを確認してから取り除く。
失敗は非ゼロ終了。呼び出し側は古い出力の有無ではなく終了コードを確認する。

```text
vnav [--sdk] [-game garrysmod] [-threads N] [--mesh-only | --full-spots] [--walk-stairs] [--cuda-vis]
     [--mount root ...] [--vpk pack_dir.vpk ...] [--approx-props]
     [--static-scene | --world-only] [--auto-seeds | --seed X Y Z ...]
     input.bsp [new-output.nav]
```

- BSPパスで指定すると、出力省略時はBSPと同じ場所の同名.nav。**-game と拡張子なしのマップ名**の組み合わせなら garrysmod/maps/名前.bsp を読み、カレントディレクトリに 名前.nav を出力する。
- `-threads N` または `--threads N`：1～128。標準は論理CPU数と4の小さい方。従来版では高さ・接続候補も並列化。SDK モードのメッシュは直列。両方で高速な視認・遭遇・狙撃の集約順を固定する。
- `--auto-seeds`：既定の最初の info_player_start に加え、BSPの空間区画、地上の info_node、広い水平ブラシの上面などを起点候補とする。地面を再確認し、sky_camera の区画を候補から除く。全フロアを発見する保証はなく、孤立した屋上等も拾いうる。
- `--seed X Y Z`：既定の起点を置換。複数ならオプションごと繰り返す。XYは25刻みに丸め、Zは床の近くを指定。複数の指定では低い床を先に生成。
- `--walk-stairs`：通常はSDKに合わせて、階段エリアから18を超える上りジャンプはつながない。このオプションでは、前後が階段で、間に複数の平らな踏面とサンプリング用の箱が通れる空間を5単位刻みで確認したときだけ上りもつなぐ。段差24の壁と高さ8が3段の階段を区別する。エリア形状・起点はそのまま。個別のBotの通行保証ではない。
- 標準はメッシュ・隠れ場所・可視性を生成する。遭遇情報と狙撃分類は省く。
- `--full-spots`：遭遇情報と狙撃分類を追加する。エリアごとに異なる2つの出口を選び、順に通る全経路で、移動中に初めて見える隠れ場所とその出現位置を記録する。狙撃に向く隠れ場所には属性を付ける。接続は変更しない。チーム到達時間や照明の追加解析は含まない。
- `--mesh-only`：これらの解析を省き、未解析フラグで保存。`--full-spots` や `--cuda-vis` とは併用不可。
- `--cuda-vis`：可視性の計算だけを GPU と CPU で分担する。省略時は CPU のみ。ビルド条件は下の「CUDA を使う場合」を参照。

### 素材と省略の扱い

- `-game` / `--game`：garrysmod/ を指定。直下の models と garrysmod_dir.vpk、隣の sourceengine/ の hl2_misc、content_hl2、content_cstrike、最後に fallbacks の既存VPKを検索。アドオンや他ゲームは自動マウントしない。
- `--mount`：モデルファイルを配置したコンテンツのルート（models の親）を追加。例：`--mount "%GM%\addons\testmaps"`。
- `--vpk`：ほかのゲーム等の `*_dir.vpk` を追加。展開不要。検索は個別ファイルのルート、次にVPKの順。各グループ内では明示指定を先に指定順、次に -game の探索先とする。
- `--static-scene`：対応する静的プロップ・ブラシと検証できたハシゴを含めるが、未知のエンティティや親付き・回転ブラシ等を省く。動作中の扉等は再現しない。**通れない場所に経路ができる可能性がある。**
- `--approx-props`：PHYが見つからないモデルをMDLの外接箱で近似し警告する。MDLもなければ失敗。破損したPHYを近似に置き換えることはしない。
- `--world-only`：静的プロップ・ブラシエンティティ等を除く地形診断用。モデル指定と併用不可。ほかのモードが勝手にこの設定に切り替わることはない。

## ビルドと検証

Windows x64、MSVC、CMake 3.20以上、Ninja。検証と SDK のビルドに Python 3.10 以上。
作業領域の `build.cmd` を引数なしで実行すると、従来版だけをビルドする。`build.cmd sdk` で CPU 版、`build.cmd cuda` で CUDA も使える版を作る。後の2つは `vnav.exe --sdk` と `vnav_ref.exe` を有効にする。CMake から直接構成する場合は `-DVNAV_SDK=ON` を指定する。
このREADMEのあるSDKの src/utils/vnav から、作業領域を一つ指定する：

```bat
call build.cmd "%WORK%"
python -B test.py "%WORK%"
python -B test.py "%WORK%" --gmod "%GM%"
python -B test.py "%WORK%" --gmod "%GM%" --corpus --vpk "%TF%"
python -B test.py "%WORK%" --gmod "%GM%" --stress
python -B test.py "%WORK%" --gmod "%GM%" --stress-spots
```

作業領域直下のラッパーからはWORK引数を省く。ビルドと試験を同時に行わない。
基本試験は build/ の下表の最初の4件のNAVを削除・再生成する。編集したNAVをそこに置かない。
比較元 reference/ は読み取り専用。追加試験は一時領域の vnav-check/ の同じパスを再利用し、終了時に取り除く。ゲームの起動・書き込みは行わない。

|入力|比較する内容|
|---|---|
|map、dev_1_simple_cube|各204バイト。純正と完全一致|
|corridor|1167バイト。可視性の順だけ正規化して純正と一致|
|dev_2_displacement|2463バイト。可視性の順と角・隠れ場所のZ誤差（許容1/16384、実測最大1/65536）以外を全バイト比較|
|gm_flatgrass（--gmod）|配布NAVの3層1,510,866セルの位置・高さと一致。階ごとの到達範囲、1/4スレッドのバイト一致も検査。分割は855対853で異なる|
|dev_6_single_sprp（--gmod）|回転モデルの上下階、起点の順序、台からの一方向落下|
|gm_construct（--corpus）|配布NAVと25単位セルの中心で比較。多層を含め同一XYで高さ差18以内を照合し、参照側の不足・生成側の余分を別々に集計。低い出口のハシゴ、湖底までの往復経路、1/4スレッドのメッシュ一致を検査|

基本試験には橋の上下、片道落下、125単位の段差が3つ続く経路、探索の上り200/201・下り399/400の境界、両軸の階段と途中に1段だけ高い壁を入れた対照も含む。純正 nav_generate で2回採取したファイルとBSPのハッシュ、薄壁、低天井、途中を塞いだハシゴ、可視性の継承、上書き防止、破損データ等も検査する。

- `--corpus` はローカルの maps/、addons/testmaps/maps/ を未解析で一括検査する。省略・近似が必要な場合のみ試験側が明示オプションで再実行し、使用モードを表示。**生成できることは純正との一致を意味しない。** 回転箱2,500個の上面は配置と回転角から独立に計算した4,499セルと照合する。TF2のVPK指定は prop.bsp の月面橋に必要。
- `--stress` は splashtest_manyprops、gm_construct、gm_blackberry_skatepark の可視性まで4スレッドで生成する。後二者は静的シーン、gm_construct は自動起点。1ファイルずつ読み返し、参照先・継承・ラダーを検査。時間は検査を除くプロセス実行時間。Windowsでは低優先度で起動しピーク常駐量も報告。通常の回帰試験では実行しない。
- `--stress-spots` は同じ3枚を `--full-spots` で検査する。各面の出入口から順序付き経路を列挙し、件数・方向・並びと隠れ場所の参照・出現位置の順番を確認する。可視行や経路は逐次読み出し、全件をメモリに展開しない。`--stress` とは別に実行する。

- `--sdk-field` は `vnav.exe --sdk --full-spots` で大量の箱、Construct、スケートパークを検証する。Construct は自動起点ではなく最初のスポーンとハシゴ端から探索する。上の2つの負荷試験とは択一。

### CUDA を使う場合

**CPU だけでも両方の生成方式を使える。** 可視性が重いときは CUDA 対応でビルドし、`--cuda-vis` を指定する。

```bat
cd /d "%WORK%"
call tree\src\utils\vnav\build.cmd "%WORK%" cuda
build\vnav.exe --sdk --full-spots --cuda-vis -threads 4 -game "%GM%" --static-scene gm_blackberry_skatepark build\park-sdk.nav
build\vnav.exe --full-spots --cuda-vis -threads 4 -game "%GM%" --static-scene --auto-seeds gm_construct build\construct-gpu.nav
```

- 動作確認：Windows x64、CUDA Toolkit 12.9、RTX 2070 SUPER、NVIDIA ドライバー 621.14。通常の MSVC に加えて `nvcc` 用の MSVC v143 (14.44) が必要。[cuda-build.cmd](cuda-build.cmd) は最新の VS インストールからこれを選ぶ。`VNAV_NVCC_HOST` で対応ツールセットの版を変更可能。対象は `sm_75`。SDK 2013 のソースと Python も必要。
- 省略すれば GPU を初期化しない。CUDA なしのビルド、GPU 初期化失敗、メモリ不足等で GPU を指定した場合はエラー終了し、NAV は保存しない。`vnav.exe` なら `--cuda-vis` を外す。比較用 `vnav_ref.exe --compile` なら `--fast-vis` に替える。`--fast-vis` と `--cuda-vis` は択一。
- `test.py` の `--sdk`、`--sdk-field`、`--stress`、`--stress-spots` に `--cuda` を加えると、同一メッシュの CPU と CUDA を比較する。負荷試験では1ファイルずつ検証し、ファイル全体の SHA-256 が違えば失敗。ピークはプロセスの常駐量で、VRAM の測定ではない。小さいマップでは GPU 初期化や転送で遅くなることがある。
- [analysis.cpp](src/analysis.cpp) で距離・PVS を絞り、[visibility.cu](src/visibility.cu) で最大65,536組ずつ両方向を判定。大きな面は32レーンでサンプルを分担する。GPU で判定が済んだ向きは計算し直さない。箱の初期重なりや終点の丸めだけが問題なら、CPU はその箱の衝突だけを精密に調べる。視点が固体内にある場合などは、その向きの視線も CPU で調べる。可視性に2スレッド以上を使うときは、前の行群の確定・次の行群の準備と GPU の処理を並行できる。保存順は変えない。`CUDA:` の時間は転送込みバッチの合計で、可視性全体の時間に含まれる。
- `vnav.exe --full-spots --cuda-vis` は4スレッド以上かつ1,024エリア以上で、可視性と遭遇解析を同時に進める。指定スレッドの半分（端数切り捨て）を可視性に、残りを遭遇解析に使い、先に終わった側から狙撃分類を引き受ける。**並行区間の時間は足し合わせない**。比較版では `--fast-spots --cuda-vis` が同じ方式。CPU のみ、あるいは小規模な場合は工程を順に実行する。
- `build\vnav_ref.exe --self-test --cuda-vis` で、箱だけの再検査と視点が埋まる場合の再検査を含む簡易試験を実行できる。CPU 専用では `--cuda-vis` を省く。

### ハシゴの確認範囲

縦の `func_useableladder` と対応する薄いブラシの組に対し、通過空間、上下の床、正面の降り口を検査する。前方に1つだけ降り口がある場合に対応し、斜め・横に降りるタイプや、梁で塞がった経路を接続できるとは限らない。SDK モードでは SDK 原文の端点探索・接続を使い、通常の高さ55の探索が入れない降り口に限って周囲を高さ36でも調べ、不足する面を追加する。保存前に実測した両端に対して面を再検証する。

Construct の実機テストでは、上下の面から同じ梯子を読み戻せた。ただし既定の `Path:Compute` では経路にならなかった。試験用 NextBot は当たり判定が24×24×36で、ハシゴの長さを使う経路コストを指定した。上りでは2単位のジャンプで接地を外し、上端と出口まで速度を制御した。**NAV ファイルだけで既存 Bot に登る動作が追加されるわけではない。**

## 実装と制限

- bsp.cpp：非圧縮の必要ランプ、ワールドブラシ、ブラシモデル、変位面、リーフ、PVSを読む。未対応の形式やエンティティは標準ではエラー。すべてのコンテンツ属性を再現するわけではない。
- props.cpp：Source 2013系 sprp v4/5/6/10 の既知のサイズ。SOLID_NONE / SOLID_BBOX / SOLID_VPHYSICS。VPK v1/2、単一ソリッドの VPHY / IVPS に対応。BSP内蔵ZIP・複合ソリッド・スケール付きモデル等は未対応。
- collision.cpp：ブラシと変位三角形を空間分割し、点と箱の衝突判定を共通化。同時に当たる面は入力順で決定。スカイ面や変位面の裏側への誤生成を抑える。
- sampling.cpp：XYごとに複数の床と頭上限界を持ち、隣のどの床へ移れるかを向きごとに検査。四隅が同じサンプルで閉じたセルだけを矩形化する。平面・立体の衝突判定は共通。水平・立位と確定した区画だけ射影と面検査を省略。
- mesh.cpp：矩形化・結合・分割・隣接と落下を計算。複数の投影に分かれた段差も実測した縁から接続する。複雑な立体交差、障害物上面（OBSTACLE_TOP）、細い段差、しゃがみは未対応部分あり。
- stairs.cpp：結合前のジャンプ面、分割後の6測線によるSTAIRS属性、任意の上り補完。SDKの探索限界（上り200、下り400未満）と実際にジャンプできる高さは異なる。SDKの全補正を移植したわけではない。
- ladder.cpp：対応する薄い矩形ブラシと垂直の func_useableladder が揃い、上下に接地と通過空間のある場合のみ。通常の高さ55の探索とは別に、確認した出口付近に限り高さ36で再探索。前方の出口1か所に対応。斜め・分岐・未接続は非対応。
- analysis.cpp、visibility.h：角の遮蔽、両方向の視認判定、隣接エリアからの差分圧縮。pvs.cpp はワールド分割面をたどり、先に列挙された面の格子点からのPVSと相手の目の高さの箱を照合。PVSがなければ衝突判定を使う。直前の遮蔽物は向きごとに箱で再検査し、単一の凸形状が中心と対象の全視線を遮るときだけレイ判定を省く。密な可視リストは内部だけ2ビットで保持。打消しを含む差分は明示リスト。
- [tactics.cpp](src/tactics.cpp)：遭遇経路では入口で既に見えた場所と、最初に見えた時に正面・背後だった場所を除外。同じエリアの全経路から1つの凸形状で隠れると確認できた地点は、固体内から始まる視線がない経路に限り再調査を省く。エリア別に並列処理し、各経路を出現位置の丸め前に出現順・ID順に戻す。狙撃分類は1,500単位以上の視線が1本通れば最高評価。先行検査で確定しなければ、元の面・行・列の順に最長記録を更新した点だけで範囲を広げる。
- nav.cpp：既存ファイルは排他的作成で保護。両版ともチーム到達時間と照明の追加解析、水泳・動的な扉等は未対応。

参照実装：src/public/bspfile.h、gamebspfile.h、builddisp.cpp、src/game/server/nav_*.cpp。

## 高速化で変わった箇所を SDK 原版と比べる

`vnav_ref.exe` は **SDK 2013 の生成処理を基準にした検証用コンパイラ**。通常版とは別にビルドする。同じ BSP・起点で、①最初の矩形、②接続と形の推移、③保存した NAV を検査できる。ゲーム本体を実行するテストではない。既存 NAV はコンパイラの入力にしない。

作業領域に移動し、次を実行する。MSVC x64 Release、Python 3.10 以上、SDK `390fc4cd` の `src/game/server` と `src/public` が必要。通常ビルドは比較版を更新しないため、比較前は `sdk` または `cuda` で両方を更新する。

```bat
cd /d "%WORK%"
call tree\src\utils\vnav\build.cmd "%WORK%" sdk
python -B test.py --sdk
build\vnav_ref.exe reference\map\map.bsp
build\vnav_ref.exe --stages reference\corridor\corridor.bsp
```

`--sdk` は通常版の回帰、SDK 版の工程別検査、GMod 純正4枚との読み戻し比較、低天井・橋・柵・起点順と遭遇の合成試験を実行する。`--sdk --gmod "%GM%" --corpus` の組み合わせでは通常の一括試験に加え、手元の小中規模15枚で、下記の SDK 基準と3つの高速化を有効にした設定（4スレッド）を比較する。遭遇経路は出入口・方向・出現順・位置も含む。静的シーン限定・モデル近似許可。視認リストの格納順だけを正規化して NAV 全体を比較する。

### SDK 基準と高速化を比較する

メッシュ検証の基準は `vnav_ref.exe` で、通常版 `vnav.exe` とは探索・形状・起点の扱いが異なる。`--compile` は先頭に置き、BSP と **未使用の出力パス** を指定する。標準は SDK のメッシュ・隠れ場所・可視性。以下はどちらも遭遇と狙撃を解析する。

```bat
build\vnav_ref.exe --compile --full-spots reference\corridor\corridor.bsp build\ref.nav
build\vnav_ref.exe --compile --fast-mesh --fast-spots --fast-vis -threads 4 reference\corridor\corridor.bsp build\ref-fast.nav
```

|比較対象|SDK 基準|高速化を選ぶ引数|変えない部分|
|---|---|---|---|
|歩行サンプル・矩形・接続と補正|既定|`--fast-mesh`|原版の探索順、`TestArea`・`BuildArea` の採用条件、結合する面と方向の優先順|
|遭遇と狙撃|`--full-spots`|`--fast-spots`|隠れ場所とメッシュ。両引数は併用不可。両方省くとこの解析はしない|
|可視性と継承圧縮|既定|`--fast-vis` または `--cuda-vis`|入力メッシュ。リストの格納順は異なる場合がある|

- 各段だけの切替も可能。例えば `--compile --full-spots --fast-vis -threads 4` と `--compile --fast-spots --fast-vis -threads 4` なら、可視性を同じ実装で固定して遭遇・狙撃だけを比較できる。`-threads 1～128` は `--fast-vis`、`--cuda-vis`、`--fast-spots` にだけ有効で、比較版の既定は1。メッシュ生成は直列。
- `--fast-mesh` はサンプリング時の近くの衝突候補を最大4,096区画まで再利用し、形状が密なら全体の探索木に戻す。しゃがみ位置の調査では、同じノードの四隅で共通の上昇限界を必要なときだけ測る。[cover.inc](sdk/cover.inc) は東に続く未被覆セルの幅と西辺の高さから試せる最大の矩形を絞り、同じ大きさでは元の順に調べる。判定済みの高さを別の階に使い回さない。水平の段差探索では往復とも衝突条件が変わらない高さだけを飛ばす。[graph.inc](sdk/graph.inc) は片道の移動も含めて両端の参照履歴を取り、結合や削除の際に調べ直す範囲を絞る。結合・正方形への分割・ジャンプ面の削除では、参照をその場で更新し、配列の詰め直しだけを各工程の末尾でまとめて行う。`--stages --fast-mesh` で中間結果も検証できる。
- `--mesh-only` は解析を省略し、未解析として保存。`--fast-mesh` の併用は可。SDK の可視性は不可視の面対も保持するので2,048面まで。超える場合は `--fast-vis`、`--cuda-vis`、`--mesh-only` のいずれかを指定する。SDK のノード上限は200万。増分生成は未対応。比較版ではスポーンか `--seed X Y Z` を指定し、自動起点は使えない。
- `SDK:` はメッシュ生成から指定した解析の完了までの経過時間、`SDK visibility` / `VNAV visibility` / `CUDA+CPU visibility` は可視性と継承圧縮を含む時間。BSP 読込と保存は別。各工程の `traces` は衝突問い合わせの回数で、まとめて遮蔽を証明する検査は個別の射線に数えない。保存は共有の NAV v16 ライター。1経路の出現数は255件まで。超える場合は先頭255件を保存し警告する。

### 中間結果を読む

`--compile` なしではファイルを出力せず、JSON を標準出力へ返す。以下は指定した BSP を一度だけ読み、同じ衝突形状と起点を両サンプラーに渡した結果。

- `seeds`：丸めと接地後の入力順。複数なら通常版と同じく低い床から、同じ高さなら指定順。SDK が調べた個数は `sdkExaminedSeeds`、探索を新しく始めた個数は `sdkSeeds`。ハシゴのない新規生成では、途中に探索済みの印があると後続の印を調べない場合がある。
- `sdk` / `optimized`：それぞれの初期矩形を作成順に列挙。1件は `[左,上,右,下,北西Z,北東Z,南東Z,南西Z,初期属性,ジャンプ候補0/1]`。ジャンプ候補は初期矩形に対して別に判定する。矩形数や順序の一致だけでは、最終的な接続や経路の一致は分からない。
- `sdkLadderEnds`（`--stages`）：SDK が選んだ候補の面 ID（下、上前、上左、上右、上後ろ）。0 は候補なし。保存する正面の接続はその後に実測で選び直すため、最終結果の確認には NAV を読む。
- `sdkObstacles`：18を超える障害物を記録した方向付きの辺。1件は `[始点X,Y,Z,方向,高さ,開始距離,終了距離]`。方向は北・東・南・西の順に0～3。
- `sdkIsolatedTops`：ジャンプ候補でない1マスの矩形を**隣接なし**として、SDK の `RaiseAreasWithInternalObstacles` だけを実行した別実験。`[sdk配列の0始まりの位置,変更後の矩形]` を返す。階段の隣での削除、別の面との間に上面を新設する処理、重なり修正は含まない。
- `--stages` では単体実験の代わりに `sdkStages` を出力。`connected` → `merged` → `overhangs` → `squared` → `stairs` → `jumpsRemoved` → `obstacles` → `fixed` の8工程。各行は `[面ID,矩形,中心Z,北への接続ID列,東,南,西]`。矩形の属性・ジャンプ欄は各工程時点の値で、中心Zは角の単純平均とは限らない。

### SDK 原文と置換した部分

[extract.py](sdk/extract.py) は入力の改行を正規化して SHA-256 を検査し、指定行を固定ビルド先に取り込む。版が違えば停止。`CreateNavAreasFromNodes` は初期矩形の直後で区切り、同じ状態から後処理を再開。8工程の境界で観測する。高速版を選んだときだけ、SDK の関数内でも格子座標の索引、段差の省略、矩形の不採用位置の記録、接続先の索引を使う。

[bridge.cpp](sdk/bridge.cpp) と [vis_adapter.inc](sdk/vis_adapter.inc) がゲーム DLL の代わりに設定値、トレース、PVS、ハッシュのバケット選択、直列のジョブ実行と LIFO 待ち列を用意する。SDK の `ComputeVisibilityToMesh`、`ComputeVisToArea`、`ComputeVisibility`、`ComputeVisibilityDelta`、`EndVisibilityComputations` を使用。エンジン専用アロケータを避けるため可視リストは SDK 内の通常の CUtlVector 分岐を使う。

両版で共有するのは BSP・モデル読込、独立した衝突判定、PVS の点・箱検索と保存形式。VIS がなければ候補を棄却しない。SDK 版と高速版が一致しても、共有部分の誤差、GMod 固有の挙動、作者の起点や手動編集の差は検証できない。ゲーム内のロード・実走は別の検査が必要。
