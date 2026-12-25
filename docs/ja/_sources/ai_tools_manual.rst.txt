探索アルゴリズム一覧
=============================================

探索の目的に合う手法名をクリックすると、その手法の引数と使用例を確認できます。
表の「物性数」は、候補表のうち **探索に使う物性の数** です。
「学習データ」は、探索を始める前に測定済みの物性値や相ラベルが必要かどうかを示します。

.. list-table::
   :header-rows: 1
   :widths: 15 41 15 29

   * - 手法
     - 用途
     - 物性数
     - 学習データ
   * - :ref:`RE <method-re>`
     - ランダム探索
     - 1 以上
     - 不要
   * - :ref:`DOE <method-doe>`
     - 実験計画法
     - 1 以上
     - 不要
   * - :ref:`ES <method-es>`
     - 網羅的探索
     - 1 以上
     - 不要
   * - :ref:`PHYSBO <method-physbo>`
     - ベイズ最適化
     - 1 以上
     - 必要
   * - :ref:`BOMP <method-bomp>`
     - プロセス条件を共有するベイズ最適化
     - 1 以上
     - 必要
   * - :ref:`COMBI <method-combi>`
     - 組成スプレッド探索
     - 1
     - 必要（``physbo_score = "RE"`` なら不要）
   * - :ref:`BLOX <method-blox>`
     - 物性の多様性を重視した無目的探索
     - 1 以上
     - 必要
   * - :ref:`PTR <method-ptr>`
     - 目標範囲に入る確率による探索
     - 1 以上
     - 必要
   * - :ref:`PDC <method-pdc>`
     - 相図作成
     - 1
     - 必要（2 種類以上の相ラベル）
   * - :ref:`BALD <method-bald>`
     - 分類モデルの情報利得による探索
     - 1
     - 不要（2 クラス未満ではランダム探索）
   * - :ref:`LSE <method-lse>`
     - しきい値を境にした領域推定
     - 1
     - 必要（2 件以上）
   * - :ref:`NTS <method-nts>`
     - しきい値を用いたサンプリング
     - 1
     - 必要
   * - :ref:`RSVM <method-rsvm>`
     - ランキング学習
     - 1
     - 必要
   * - :ref:`SLESA <method-slesa>`
     - 逆温度を変えながら行う探索
     - 1
     - 初回は不要（ランダム探索）
   * - :ref:`LLMEP <method-llmep>`
     - 言語モデルによる実験計画
     - 1 以上
     - 不要

.. _selection-arguments:

各手法に共通する引数
--------------------------------------------

``nimo.selection`` には、``method`` から ``num_proposals`` までの五つの引数を必ず指定します。
各例の ``candidates`` には、:doc:`basic_usage` の形式で用意した候補表を指定してください。

.. list-table::
   :header-rows: 1
   :widths: 26 18 56
   :class: nimo-arguments

   * - 引数
     - 必須・既定値
     - 指定方法
   * - ``method``
     - 必須
     - 一覧の手法名を文字列で指定します。例は ``"PHYSBO"`` です。
   * - ``input_file``
     - 必須
     - 候補表をヘッダー付きのリストまたは CSV のパスで指定します。
   * - ``output_file``
     - 必須
     - ``None`` なら提案表をリストで返します。``"proposals.csv"`` などのパスを渡すと表を保存し、``selection`` インスタンスを返します。
   * - ``num_objectives``
     - 必須
     - 候補表の右端にある物性列の総数です。5 物性から 2 物性を選ぶ場合も ``5`` です。
   * - ``num_proposals``
     - 必須
     - 1 回に提案する実験条件の数を正の整数で指定します。
   * - ``objective_indices``
     - ``None``
     - 探索に使う物性を 0 始まりの番号で指定します。``[0, 3]`` なら 1 番目と 4 番目です。省略すると全物性を使います。

**一部の物性値が得られていない場合**

対象物性が複数ある場合、学習に使う測定値と再提案する候補を別々に設定できます。対応する手法の表にも引数を記載しています。具体例は :doc:`objectives` を参照してください。

.. list-table::
   :header-rows: 1
   :widths: 26 18 56
   :class: nimo-arguments

   * - 引数
     - 必須・既定値
     - 指定方法
   * - ``partial_observations``
     - ``False``
     - ``True`` なら、ほかの対象物性が未測定でも、その物性の測定値を学習に使います。
   * - ``repropose_partial``
     - ``True``
     - 対象物性の一部だけが測定済みの候補も提案されます。``False`` なら対象物性がすべて未測定の候補に限ります。

``partial_observations = True`` で学習できるのは BLOX と PTR です。PHYSBO と BOMP の多目的探索では ``False`` のままにします。

以下の表の既定値は、引数を省略したときに各手法が実際に使う値です。``output_res`` と ``training_res`` は省略するとファイルを作成しません。``output_file = None`` でも、診断ファイルやログは別途保存されることがあります。

.. _method-re:

.. _re:

RE　ランダム探索
------------------------------------------------------------------------------------------

提案対象から重複なく無作為に選びます。測定値がまだないときの初期実験にも使えます。``process_X`` を指定する場合、同じ条件で提案数を満たすグループが必要です。

.. list-table::
   :header-rows: 1
   :widths: 26 18 56
   :class: nimo-arguments

   * - 引数
     - 必須・既定値
     - 指定方法
   * - ``re_seed``
     - ``None``
     - 乱数の種を整数で指定します。例では ``7`` を使います。
   * - ``process_X``
     - ``None``
     - ``[0]`` なら 1 列目の値をそろえ、``{0: 100}`` なら 100 に固定します。指定例は :ref:`BOMP <method-bomp>` を参照してください。
   * - ``repropose_partial``
     - ``True``
     - 対象物性の一部だけが測定済みの候補も提案されます。``False`` なら対象物性がすべて未測定の候補に限ります。

.. code-block:: python

   import nimo

   batch = nimo.selection(method = "RE",
                          input_file = candidates,
                          output_file = None,
                          num_objectives = 1,
                          num_proposals = 2,
                          re_seed = 7)

.. _method-doe:

.. _doe:

DOE　実験計画法
------------------------------------------------------------------------------------------

記述子空間に実験点を配置します。物性値の大小を使わないので、測定前にも使えます。例では点の入れ替えを行う ``"distance"`` を使います。

.. list-table::
   :header-rows: 1
   :widths: 26 18 56
   :class: nimo-arguments

   * - 引数
     - 必須・既定値
     - 指定方法
   * - ``mode``
     - ``"distance"``
     - ``"distance"`` は点間の最小距離を大きくし、``"greedy"`` は既存の点から遠い候補を順に追加します。``"d_optimal"`` は 2 次モデルの D 最適計画、``"lhs"`` はラテン超方格法です。
   * - ``max_iter``
     - ``1000``
     - ``"distance"`` と ``"d_optimal"`` で、選んだ候補の入れ替えを試す回数です。
   * - ``repropose_partial``
     - ``True``
     - 対象物性の一部だけが測定済みの候補も提案されます。``False`` なら対象物性がすべて未測定の候補に限ります。除外した部分観測の候補は既存の実験点として扱います。

.. code-block:: python

   import nimo

   batch = nimo.selection(method = "DOE",
                          input_file = candidates,
                          output_file = None,
                          num_objectives = 1,
                          num_proposals = 2,
                          mode = "distance",
                          max_iter = 1000)

.. _method-es:

.. _es:

ES　網羅的探索
------------------------------------------------------------------------------------------

候補表の上から順に提案します。残りが要求数より少ない場合は残りの候補だけを返します。部分観測の行が繰り返し選ばれる場合は、以下の設定を変更できます。

.. list-table::
   :header-rows: 1
   :widths: 26 18 56
   :class: nimo-arguments

   * - 引数
     - 必須・既定値
     - 指定方法
   * - ``repropose_partial``
     - ``True``
     - 対象物性の一部だけが測定済みの候補も提案されます。``False`` なら対象物性がすべて未測定の候補に限ります。

.. code-block:: python

   import nimo

   batch = nimo.selection(method = "ES",
                          input_file = candidates,
                          output_file = None,
                          num_objectives = 1,
                          num_proposals = 2)

.. _method-physbo:

.. _physbo:

PHYSBO　ベイズ最適化
------------------------------------------------------------------------------------------

測定済みの物性値をもとに、次に実験する候補を選びます。学習には対象物性がすべてそろった行を使います。初期データがない場合は :ref:`RE <method-re>` や :ref:`DOE <method-doe>` を使います。多目的の例は :doc:`objectives` を参照してください。

.. list-table::
   :header-rows: 1
   :widths: 26 18 56
   :class: nimo-arguments

   * - 引数
     - 必須・既定値
     - 指定方法
   * - ``physbo_score``
     - 単目的 ``"EI"`` 、多目的 ``"TS"``
     - 単目的では ``"EI"`` （期待改善量）、``"PI"`` （改善確率）、``"TS"`` （トンプソンサンプリング）を選べます。多目的では ``"TS"`` 、``"EHVI"`` 、``"HVPI"`` を使えます。
   * - ``minimization``
     - ``False``
     - デフォルトでは，物性値を最大化します．
   * - ``repropose_partial``
     - ``True``
     - 対象物性の一部だけが測定済みの候補も提案されます。``False`` なら対象物性がすべて未測定の候補に限ります。
   * - ``output_res``
     - ``None``
     - ``True`` で予測値や評価結果を ``output_res.csv`` に保存します。
   * - ``training_res``
     - ``None``
     - ``True`` で学習に使った候補の予測結果を ``training_res.csv`` に保存します。

.. code-block:: python

   import nimo

   batch = nimo.selection(method = "PHYSBO",
                          input_file = candidates,
                          output_file = None,
                          num_objectives = 1,
                          num_proposals = 2,
                          physbo_score = "EI",
                          minimization = False)

PHYSBO を使用した際は、以下の文献を引用してください。

.. include:: ../shared/citations/physbo.rst

.. _method-bomp:

.. _bomp:

BOMP　プロセス条件を共有するベイズ最適化
------------------------------------------------------------------------------------------

複数の試料を同じ温度や時間で処理するときに使います。例では 2 列目の記述子が共通の候補を 2 件選びます。対象物性がすべてそろった行で学習します。

.. list-table::
   :header-rows: 1
   :widths: 26 18 56
   :class: nimo-arguments

   * - 引数
     - 必須・既定値
     - 指定方法
   * - ``process_X``
     - 2 件以上で必須
     - 記述子の列番号は 0 から数えます。辞書で指定すると、数値はその値に固定し、``None`` はバッチ内で共通の値を探索します。列番号のリストでも指定できます。
   * - ``physbo_score``
     - 単目的 ``"EI"`` 、多目的 ``"TS"``
     - 単目的では ``"EI"`` （期待改善量）、``"PI"`` （改善確率）、``"TS"`` （トンプソンサンプリング）を選べます。多目的では ``"TS"`` 、``"EHVI"`` 、``"HVPI"`` を使えます。
   * - ``minimization``
     - ``False``
     - デフォルトでは，物性値を最大化します．
   * - ``repropose_partial``
     - ``True``
     - 対象物性の一部だけが測定済みの候補も提案されます。``False`` なら対象物性がすべて未測定の候補に限ります。
   * - ``output_res``
     - ``None``
     - ``True`` で予測値や評価結果を ``output_res.csv`` に保存します。
   * - ``training_res``
     - ``None``
     - ``True`` で学習に使った候補の予測結果を ``training_res.csv`` に保存します。

.. code-block:: python

   import nimo

   batch = nimo.selection(method = "BOMP",
                          input_file = candidates,
                          output_file = None,
                          num_objectives = 1,
                          num_proposals = 2,
                          process_X = [1])

**プロセス条件の指定例（BOMP・RE 共通）**

候補表の記述子が「組成、温度、時間」の順に並んでいるとします。温度の列番号は 1、時間は 2 です。

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - ``process_X``
     - 提案する実験条件
   * - ``[1, 2]`` または ``{1: None, 2: None}``
     - 温度と時間を全試料でそろえます。両方の値を探索手法が選びます。
   * - ``{1: 100, 2: 50}``
     - 温度を 100、時間を 50 に固定し、組成を選びます。
   * - ``{1: 100, 2: None}``
     - 温度を 100 に固定し、全試料に共通の時間と各試料の組成を選びます。

例えば、``process_X = {1: 100, 2: None}`` の場合、BOMP は次の手順で試料を選びます。

1. 温度が 100 の候補を時間ごとに分け、提案数を満たせるグループを残します。
2. 残った候補の中から、獲得関数に基づいて PHYSBO が 1 件選びます。この候補の時間をバッチ全体で使います。
3. 温度と時間をそろえた候補の中から、PHYSBO が ``num_proposals`` 件の試料を選びます。

RE では、最初に無作為に選んだ候補の時間をバッチ全体で使います。

BOMP では、**固定条件で絞り込むのは提案対象だけです。**
例えば、温度を 100 に固定しても、対象物性がすべて測定済みなら、温度が 80 や 120 のデータも学習に使います。

固定値と候補表の数値の差が絶対値で ``1e-10`` 以下なら、一致とみなします。
例えば、``0.1 + 0.2`` を指定すると、候補表の ``0.3`` と一致します。提案には候補表の元の値を使います。

指定した値や組み合わせが候補表にない場合や、
同じ条件で提案できる候補が ``num_proposals`` 件に満たない場合は、``ValueError`` が発生します。

.. _method-combi:

.. _combi:

COMBI　組成スプレッド探索
------------------------------------------------------------------------------------------

組成の合計を 100 として、2 元素の比率を変えた組成系列を生成します。例は 3 元系です。生成された組成の候補 ID は ``-1`` のため、``output_update`` では登録できません。

.. list-table::
   :header-rows: 1
   :widths: 26 18 56
   :class: nimo-arguments

   * - 引数
     - 必須・既定値
     - 指定方法
   * - ``num_proposals``
     - 必須
     - 組成系列の点数です。2 以上の整数を指定します。
   * - ``combi_ranges``
     - 必須
     - 元素ごとに組成の下限と上限を整数で指定します。``[[10, 90]] * 3`` は 3 元素とも 10～90 の範囲です。
   * - ``spread_elements``
     - 必須
     - 組成を変える元素の組を列番号のペアで指定します。``[[0, 1]]`` なら最初の 2 元素だけを変えます。
   * - ``physbo_score``
     - ``"EI"``
     - ``"EI"`` 、``"PI"`` 、``"TS"`` は :ref:`PHYSBO <method-physbo>` と同じです。``"RE"`` ではランダムに選びます。
   * - ``minimization``
     - ``False``
     - デフォルトでは，物性値を最大化します．

.. code-block:: python

   import nimo

   batch = nimo.selection(method = "COMBI",
                          input_file = candidates,
                          output_file = None,
                          num_objectives = 1,
                          num_proposals = 2,
                          combi_ranges = [[10, 90]] * 3,
                          spread_elements = [[0, 1], [0, 2], [1, 2]])

COMBI を使用した際は、以下の文献を引用してください。

.. include:: ../shared/citations/combi.rst

.. _method-blox:

.. _blox:

BLOX　物性の多様性を重視した無目的探索
------------------------------------------------------------------------------------------

物性空間での新規性（Stein novelty）をもとに、既存の試料と異なる性質をもつ試料を探します。比較のため、対象物性がすべてそろった行が少なくとも 1 行必要です。

.. list-table::
   :header-rows: 1
   :widths: 26 18 56
   :class: nimo-arguments

   * - 引数
     - 必須・既定値
     - 指定方法
   * - ``blox_batch_mode``
     - ``"fixed"``
     - **複数の実験条件を一度に選ぶ場合** （``num_proposals >= 2``）の学習方法を指定します。``"fixed"`` は最初に一度だけ学習し、``"refit"`` は 2 件目以降を選ぶ前に毎回再学習します。どちらも選んだ候補の予測値を使って新規性を更新します。
   * - ``partial_observations``
     - ``False``
     - ``True`` なら、ほかの対象物性が未測定でも、その物性の測定値を学習に使います。
   * - ``repropose_partial``
     - ``True``
     - 対象物性の一部だけが測定済みの候補も提案されます。``False`` なら対象物性がすべて未測定の候補に限ります。
   * - ``output_res``
     - ``None``
     - ``True`` で予測値や評価結果を ``output_res.csv`` に保存します。

.. code-block:: python

   import nimo

   batch = nimo.selection(method = "BLOX",
                          input_file = candidates,
                          output_file = None,
                          num_objectives = 2,
                          num_proposals = 2,
                          blox_batch_mode = "fixed")

BLOX を使用した際は、以下の文献を引用してください。

.. include:: ../shared/citations/blox.rst

.. _method-ptr:

.. _ptr:

PTR　目標範囲に入る確率による探索
------------------------------------------------------------------------------------------

対象物性がすべて目標範囲に入る確率を評価します。例では 1 番目の物性は 0.3～0.8、2 番目は測定値の最小値～1.0 が目標です。各物性に学習データが必要です。部分観測の例は :doc:`objectives` を参照してください。

.. list-table::
   :header-rows: 1
   :widths: 26 18 56
   :class: nimo-arguments

   * - 引数
     - 必須・既定値
     - 指定方法
   * - ``ptr_ranges``
     - 必須
     - 対象物性の順に ``[下限, 上限]`` を並べます。``"min"`` と ``"max"`` は各物性の学習データの最小値と最大値です。
   * - ``partial_observations``
     - ``False``
     - ``True`` なら、ほかの対象物性が未測定でも、その物性の測定値を学習に使います。
   * - ``repropose_partial``
     - ``True``
     - 対象物性の一部だけが測定済みの候補も提案されます。``False`` なら対象物性がすべて未測定の候補に限ります。
   * - ``output_res``
     - ``None``
     - ``True`` で予測値や評価結果を ``output_res.csv`` に保存します。

.. code-block:: python

   import nimo

   batch = nimo.selection(method = "PTR",
                          input_file = candidates,
                          output_file = None,
                          num_objectives = 2,
                          num_proposals = 2,
                          ptr_ranges = [[0.3, 0.8], ["min", 1.0]])

PTR を使用した際は、以下の文献を引用してください。

.. include:: ../shared/citations/ptr.rst

.. _method-pdc:

.. _pdc:

PDC　相図作成
------------------------------------------------------------------------------------------

数値の記述子と相ラベルから相境界を探索します。測定済みの相ラベルが 2 種類以上必要です。相ラベルには文字列も使えます。

.. list-table::
   :header-rows: 1
   :widths: 26 18 56
   :class: nimo-arguments

   * - 引数
     - 必須・既定値
     - 指定方法
   * - ``pdc_estimation``
     - ``"LP"``
     - 相の推定に ``"LP"`` （Label Propagation）または ``"LS"`` （Label Spreading）を使います。
   * - ``pdc_sampling``
     - ``"LC"``
     - ``"LC"`` は最大の予測確率が低い点、``"MS"`` は上位 2 相の確率差が小さい点、``"EA"`` はエントロピーが大きい点を優先します。
   * - ``output_res``
     - ``None``
     - ``True`` で相の予測結果を ``output_res.csv`` に、確率列と相ラベルの対応を ``output_res_classes.csv`` に保存します。

.. code-block:: python

   import nimo

   batch = nimo.selection(method = "PDC",
                          input_file = candidates,
                          output_file = None,
                          num_objectives = 1,
                          num_proposals = 2,
                          pdc_estimation = "LP",
                          pdc_sampling = "LC")

PDC を使用した際は、以下の文献を引用してください。

.. include:: ../shared/citations/pdc.rst

.. _method-bald:

.. _bald:

BALD　分類モデルの情報利得による探索
------------------------------------------------------------------------------------------

数値の記述子と 1 列のクラスラベルを使い、相互情報量が大きい候補から選びます。観測済みのクラスが 2 種類未満の場合はランダムに選びます。

.. list-table::
   :header-rows: 1
   :widths: 26 18 56
   :class: nimo-arguments

   * - 引数
     - 必須・既定値
     - 指定方法
   * - ``bald_samples``
     - ``4096``
     - 事後分布からのサンプル数です。2 以上の整数で指定します。
   * - ``bald_lengthscale``
     - ``0.25``
     - スケーリング後の記述子空間での動径基底関数（RBF）の幅です。正の数を指定します。
   * - ``bald_prior_sd``
     - ``2.0``
     - モデルの重みに置く正規事前分布の標準偏差です。正の数を指定します。
   * - ``bald_num_centers``
     - ``21``
     - 候補から選ぶ RBF の中心点数の上限です。正の整数で指定します。
   * - ``bald_scaling``
     - ``"minmax"``
     - 記述子ごとに 0～1 に変換します。``"none"`` で元の尺度を使います。
   * - ``bald_seed``
     - ``0``
     - 事後サンプリングとランダム探索に使う非負の整数です。``None`` なら乱数の種を固定しません。
   * - ``bald_log_file``
     - ``None``
     - 診断用 JSON の保存先です。省略時は提案 CSV のパスに ``.bald.json`` を付けます。リスト出力では省略時に保存しません。

.. code-block:: python

   import nimo

   batch = nimo.selection(method = "BALD",
                          input_file = candidates,
                          output_file = None,
                          num_objectives = 1,
                          num_proposals = 2,
                          bald_samples = 4096,
                          bald_seed = 0)

.. _method-lse:

.. _lse:

LSE　しきい値を境にした領域推定
------------------------------------------------------------------------------------------

物性値がしきい値を超える領域を推定します。測定済みの行が 2 行以上必要です。例では 0.7 を中心に上下 0.05 の幅を設けます。

.. list-table::
   :header-rows: 1
   :widths: 26 18 56
   :class: nimo-arguments

   * - 引数
     - 必須・既定値
     - 指定方法
   * - ``lse_threshold``
     - 必須
     - 判定の基準値を元の物性値と同じ単位で指定します。
   * - ``lse_epsilon``
     - ``None``
     - しきい値の周囲に設ける許容範囲の全幅です。正の数を指定します。省略時は自動で決まります。
   * - ``output_res``
     - ``None``
     - ``True`` で予測値や評価結果を ``output_res.csv`` に保存します。保存先のパスも指定できます。

.. code-block:: python

   import nimo

   batch = nimo.selection(method = "LSE",
                          input_file = candidates,
                          output_file = None,
                          num_objectives = 1,
                          num_proposals = 2,
                          lse_threshold = 0.7,
                          lse_epsilon = 0.1)

LSE を使用した際は、以下の文献を引用してください。

.. include:: ../shared/citations/lse.rst

.. _method-nts:

.. _nts:

NTS　しきい値を用いたサンプリング
------------------------------------------------------------------------------------------

トンプソンサンプリングで得た値がしきい値を超える頻度に応じて、次の実験条件を選びます。

.. list-table::
   :header-rows: 1
   :widths: 26 18 56
   :class: nimo-arguments

   * - 引数
     - 必須・既定値
     - 指定方法
   * - ``sample_mode``
     - 必須
     - 初期しきい値を決めます。``"aggressive"`` 、``"moderate"`` 、``"conservative"`` の順に、学習値の 99、95、90 パーセンタイルを使います。
   * - ``minimization``
     - ``False``
     - デフォルトでは，物性値を最大化します．
   * - ``output_res``
     - ``None``
     - ``True`` で予測値や評価結果を ``output_res.csv`` に保存します。

.. code-block:: python

   import nimo

   batch = nimo.selection(method = "NTS",
                          input_file = candidates,
                          output_file = None,
                          num_objectives = 1,
                          num_proposals = 2,
                          sample_mode = "moderate",
                          minimization = False)

NTS を使用した際は、以下の文献を引用してください。

.. include:: ../shared/citations/nts.rst

.. _method-rsvm:

.. _rsvm-svm:

RSVM　ランキング学習
------------------------------------------------------------------------------------------

測定した物性値の大小関係を学習し、候補を順位付けします。手元の候補表だけで探索する場合は ``other_datasets`` を省略できます。
測定値が異なる試料の組が 2 組以上必要です。例えば、物性値の異なる 3 試料があれば学習できます。

.. list-table::
   :header-rows: 1
   :widths: 26 18 56
   :class: nimo-arguments

   * - 引数
     - 必須・既定値
     - 指定方法
   * - ``other_datasets``
     - ``None``
     - 追加学習用の CSV パスのリストです。例は ``["past.csv"]`` です。記述子の並びをそろえ、末尾に対象物性を 1 列だけ置きます。
   * - ``minimization``
     - ``False``
     - デフォルトでは，物性値を最大化します．
   * - ``output_res``
     - ``None``
     - ``True`` で予測値や評価結果を ``output_res.csv`` に保存します。

.. code-block:: python

   import nimo

   batch = nimo.selection(method = "RSVM",
                          input_file = candidates,
                          output_file = None,
                          num_objectives = 1,
                          num_proposals = 2,
                          minimization = False)

RSVM を使用した際は、以下の文献を引用してください。

.. include:: ../shared/citations/rsvm.rst

.. _method-slesa:

.. _slesa:

SLESA　逆温度を変えながら行う探索
------------------------------------------------------------------------------------------

初回はランダムに選び、次回から逆温度を変えて探索します。
初回の測定値の最大値と最小値を使って正規化するため、初回は 2 件以上を提案し、異なる測定値が必要です。
探索中は ``num_proposals`` を変えずに使います。測定値を登録してから次の提案を行います。候補の行順と作業ディレクトリを保ち、探索ごとに別のディレクトリを使います。履歴は ``slesa_log_index.csv`` と ``slesa_log_e.csv`` に保存されます。

.. list-table::
   :header-rows: 1
   :widths: 26 18 56
   :class: nimo-arguments

   * - 引数
     - 必須・既定値
     - 指定方法
   * - ``slesa_beta_max``
     - 必須
     - 逆温度の最大値です。例では ``1.0`` まで上げます。
   * - ``slesa_beta_num``
     - 必須
     - 0 から最大値までの逆温度の段階数です。例では 5 段階に分けます。
   * - ``re_seed``
     - ``None``
     - 初回のランダム探索に使う乱数の種を整数で指定します。
   * - ``output_res``
     - ``None``
     - ``True`` で初回のランダム探索後、モデルの予測結果を ``output_res.csv`` に保存します。

.. code-block:: python

   import nimo

   batch = nimo.selection(method = "SLESA",
                          input_file = candidates,
                          output_file = None,
                          num_objectives = 1,
                          num_proposals = 2,
                          slesa_beta_max = 1.0,
                          slesa_beta_num = 5,
                          re_seed = 1)

.. _method-llmep:

.. _llmep-llm:

LLMEP　言語モデルによる実験計画
------------------------------------------------------------------------------------------

記述子と物性には文字列も使えます。候補表とプロンプトを Anthropic API に送信するため、送信できるデータか確認してください。ログには入力や応答が含まれます。実行ごとに新しいログ名と提案先を指定してください。

**プロンプトとモデル**

.. list-table::
   :header-rows: 1
   :widths: 26 18 56
   :class: nimo-arguments

   * - 引数
     - 必須・既定値
     - 指定方法
   * - ``prompt_file``
     - 必須
     - 探索目的と制約を書いたテキストファイルのパスです。候補表は自動で追加されます。
   * - ``system_prompt_file``
     - 必須
     - モデルの役割や回答方針を書いたファイルのパスです。
   * - ``llm_model``
     - 必須
     - 使用する Anthropic のモデル ID です。例では環境変数 ``NIMO_MODEL`` から読み込みます。
   * - ``api_key``
     - ``None``
     - 省略時は環境変数 ``ANTHROPIC_API_KEY`` を使います。

**提案の集約と記録**

.. list-table::
   :header-rows: 1
   :widths: 26 18 56
   :class: nimo-arguments

   * - 引数
     - 必須・既定値
     - 指定方法
   * - ``num_runs``
     - ``10``
     - 1 回の応答で求める実験計画案の数です。各案に ``num_proposals`` 件を含め、複数案を投票で集約します。
   * - ``llmep_tie_seed``
     - ``0``
     - 投票が同数になった場合に使う乱数の種です。非負の整数で指定します。
   * - ``max_tokens``
     - ``8192``
     - 1 回の応答で生成するトークン数の上限です。
   * - ``log_file``
     - ``"log"``
     - ログの保存先です。指定した名前に ``.json`` や ``.attempt_1.json`` を付けたファイルも作成します。
   * - ``repropose_partial``
     - ``True``
     - 対象物性の一部だけが測定済みの候補も提案されます。``False`` なら対象物性がすべて未測定の候補に限ります。

**Web 検索**

.. list-table::
   :header-rows: 1
   :widths: 26 18 56
   :class: nimo-arguments

   * - 引数
     - 必須・既定値
     - 指定方法
   * - ``use_web_search``
     - ``False``
     - ``True`` にするとモデルが Web 検索を利用できます。
   * - ``web_search_tool_version``
     - ``"web_search_20250305"``
     - Web 検索を有効にしたときに API に渡す検索ツールの識別子です。
   * - ``max_web_searches``
     - ``5``
     - Web 検索を有効にしたときの 1 リクエストあたりの検索回数の上限です。

環境変数 ``ANTHROPIC_API_KEY`` と ``NIMO_MODEL`` を設定し、次の 2 ファイルを用意します。例では 2 件ずつの実験計画を 3 案生成し、投票で最終的な 2 件を選びます。

.. code-block:: text
   :caption: prompt.md

   Select two samples to clarify the phase boundary at 900 degrees Celsius.

.. code-block:: text
   :caption: system.md

   You are a materials scientist planning alloy phase diagram experiments.

.. code-block:: python

   import os
   import nimo

   batch = nimo.selection(method = "LLMEP",
                          input_file = candidates,
                          output_file = None,
                          num_objectives = 1,
                          num_proposals = 2,
                          prompt_file = "prompt.md",
                          system_prompt_file = "system.md",
                          llm_model = os.environ["NIMO_MODEL"],
                          num_runs = 3,
                          log_file = "plan.md")

LLMEP を使用した際は、以下の文献を引用してください。

.. include:: ../shared/citations/llmep.rst
