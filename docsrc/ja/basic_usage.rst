基本的な使い方
======================

実験条件の候補表を用意する
---------------------------------------

NIMO では、実験する可能性のある条件を 1 行に 1 件ずつ並べた候補表を用意します。
CSV ファイルと Python のリストのどちらでも、表の構成は同じです。
Claude や ChatGPT などの大規模言語モデル（LLM）に、実験条件や制約を自然言語のプロンプトで伝えると、候補表を簡単に作成できます。

ここでは、二つの実験条件 ``x1`` 、``x2`` をそれぞれ 0、0.5、1 の 3 通りに変え、
計 9 通りの候補について、二つの物性 ``y1`` 、``y2`` を測定する例を考えます。

CSV ファイルで用意する場合
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

1. 表計算ソフトなどで、1 行目に列名を入力します。
2. 左側の列に記述子（組成や温度などの実験条件）を空欄がないように入力します。
3. 右端に測定する物性の列を用意します。予備実験の結果があれば該当するセルに入力し、**未測定のセルは空欄** にします。
4. CSV 形式で ``candidates.csv`` という名前で保存します。

次の表は 3 件の予備実験の結果を入力した例です。まだ実験を行っていない場合は、
列名を残したまま ``y1`` と ``y2`` の値をすべて空欄にします。

.. csv-table::
   :file: ../examples/candidates.csv
   :header-rows: 1
   :widths: 25 25 25 25

同じ表をテキストエディターで開くと、次のようになります。
例えば ``1,0,,`` の末尾の二つのカンマは、``y1`` と ``y2`` がどちらも空欄であることを表します。

.. literalinclude:: ../examples/candidates.csv
   :language: text

:download:`candidates.csv <../examples/candidates.csv>` をダウンロードして使うこともできます。
Python の作業ディレクトリに保存した場合は、``nimo.selection`` に ``input_file = "candidates.csv"`` と指定します。

Python のリストで用意する場合
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

先頭に列名のリストを置き、続けて実験条件ごとのリストを並べます。
**未測定の物性値には** ``None`` **と** ``""`` **のどちらも使えます。**
以下では、1 件目は ``None`` 、3 件目は ``""`` で表しています。どちらも上の CSV の空欄と同じ扱いです。

.. literalinclude:: ../examples/first_batch.py
   :language: python
   :end-before: proposals = nimo.selection

.. note::

   NumPy の ``np.nan`` も使えます。数値の ``0`` は測定値として扱います。
   CSV では ``None`` という文字列を書き込まず、セルを空欄にしてください。
   数値を使う手法では記述子を有限の数値で埋めます。分類用ラベルは :doc:`ai_tools_manual` を参照してください。

.. _candidate-constraints:

制約条件を候補表に反映する
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

例えば、上の表の ``x1`` と ``x2`` が 2 種類の添加剤の質量（g）で、合計を 1.5 g 以下にする必要があるとします。
9 通りのうち、両方を 1 g ずつ加える条件だけがこの制約を満たしません。
CSV では、探索を始める前にこの行を除き、残りの 8 通りを候補表にします。
物性値を空欄にするだけでは、未測定の候補として提案される可能性があります。

Python では、次のようにヘッダーを残し、制約を満たす行だけを選びます。

.. include:: ../shared/constraints.rst

``nimo.selection`` に ``input_file = limited_candidates`` と指定すると、例えば PHYSBO や RE はこの 8 通りの中から次の実験条件を選びます。
結果を候補 ID で登録する際も、同じ候補表を ``output_file = limited_candidates`` と指定してください。

.. note::

   COMBI は候補表にない組成も生成します。組成範囲を ``combi_ranges`` で指定し、生成された組成が実験上の制約を満たすか確認してください。

最初の提案から結果登録まで
---------------------------------------

ここでは元の 9 通りの候補表 ``candidates`` を使い、未測定の条件を上から順に選ぶ ``ES`` で 2 件を提案します。
``num_objectives`` は候補表の右端にある物性列の総数、``num_proposals`` は 1 回に提案する実験数です。

.. literalinclude:: ../examples/first_batch.py
   :language: python
   :start-at: proposals = nimo.selection

提案表の先頭列 ``actions`` はヘッダーを除き 0 から数えた候補 ID です。
この例では ID 0 と 2 が選ばれ、測定結果が ``candidates[1]`` と ``candidates[3]`` に登録されます。
結果を登録するまで候補表の行の順序は変えないでください。

:download:`first_batch.py <../examples/first_batch.py>` で候補表の作成から結果登録までをまとめて実行できます。

CSV とリストを使い分ける
----------------------------------

``nimo.selection`` は候補表を変更しません。入力と出力の形式は独立して選びます。

.. list-table::
   :header-rows: 1

   * - ``input_file``
     - ``output_file``
     - 提案の取得先
   * - CSV パスまたはリスト
     - ``None``
     - 戻り値のリスト（ヘッダーあり）
   * - CSV パスまたはリスト
     - 提案 CSV のパス
     - 指定した CSV（戻り値は ``selection`` インスタンス）

CSV を使って同じ実験を行う
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

先ほどのリストの例と同じ 2 件を、今度は CSV で提案・登録します。
:download:`candidates.csv <../examples/candidates.csv>` と :download:`csv_loop.py <../examples/csv_loop.py>`
を新しいフォルダに保存し、そのフォルダで実行してください。最後の手順で候補 CSV を更新します。

**1. 次の実験条件を 2 件提案する**

``nimo.selection`` が ``candidates.csv`` を読み、提案を ``proposals.csv`` に書き出します。

.. literalinclude:: ../examples/csv_loop.py
   :language: python
   :end-before: conditions =

**2. 提案された条件で実験する**

``nimo.proposed_conditions`` を使うと、提案 CSV から候補 ID を除いた実験条件だけを取得できます。

.. literalinclude:: ../examples/csv_loop.py
   :language: python
   :start-at: conditions =
   :end-before: values =

例えば、二つの条件で次の測定値が得られたとします。

.. list-table::
   :header-rows: 1

   * - 提案順
     - 実験条件 ``[x1, x2]``
     - 測定値 ``[y1, y2]``
   * - 1 件目
     - ``[1, 0]``
     - ``[10, 15]``
   * - 2 件目
     - ``[1, 1]``
     - ``[18, 9]``

**3. 測定値を候補表に登録する**

測定値を提案順に並べて ``nimo.output_update`` に渡します。
今度は ``proposals.csv`` が入力です。提案 CSV の候補 ID を使い、``candidates.csv`` の該当する行に測定値を書き込みます。

.. literalinclude:: ../examples/csv_loop.py
   :language: python
   :start-at: values =

相図作成チュートリアル
----------------------------------

温度と圧力から相を決める模擬装置を使い、PDC による提案と測定を繰り返します。
`ノートブック <tutorial/tutorial_jp.ipynb>`_ と `候補 CSV <tutorial/candidates.csv>`_ をダウンロードするか、
`Google Colab で公開版を開く <https://colab.research.google.com/github/NIMS-DA/nimo/blob/main/docs/ja/tutorial/tutorial_jp.ipynb>`_ ことができます。
