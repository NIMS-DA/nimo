実験結果の登録
========================

提案された条件で実験したら、``nimo.output_update`` で測定値を候補表に登録します。
**今回の測定値だけを、提案された順に渡します。** 他の候補に登録済みの値はそのまま残ります。

ここでは :doc:`basic_usage` の候補表の先頭 3 件を使います。
候補 ID 1 は測定済みで、今回は ID 0 と 2 がこの順に提案されたとします。
提案表 ``proposals`` の先頭列 ``actions`` が候補 ID です。

.. literalinclude:: ../examples/register.py
   :language: python
   :end-before: # Single objective

以下の例は上から順に実行できます。まとめて試す場合は :download:`register.py <../examples/register.py>` を使ってください。

1. 単目的の場合
-----------------------------

``num_objectives`` には候補表の右端にある物性列の総数を指定します。ここでは ``y1`` だけなので ``1`` です。
ID 0 の測定値が 10、ID 2 の測定値が 18 なら、``objective_values`` に ``[10, 18]`` を渡します。

.. literalinclude:: ../examples/register.py
   :language: python
   :start-after: # Single objective
   :end-before: # Check single

.. csv-table:: 登録前と登録後の候補表
   :header: "候補 ID", "x1", "x2", "登録前の y1", "登録後の y1"

   0, 1, 0,   未測定, 10
   1, 1, 0.5, 12,     12
   2, 1, 1,   未測定, 18

ID 1 の測定値 12 は、今回の ``objective_values`` に含める必要がありません。

2. 多目的の場合
-----------------------------

同じ 2 件の実験で、今度は ``y1`` と ``y2`` を測定します。
次の実験を提案する直前に、得られた結果をまとめて登録できます。

1 件の実験で得た値を候補表の列順 ``[y1, y2]`` にまとめます。
ID 0 の結果が ``[10, 15]`` 、ID 2 の結果が ``[18, 9]`` なら、この二つのリストを提案順に並べます。

.. literalinclude:: ../examples/register.py
   :language: python
   :start-after: # Multiple objectives
   :end-before: # Check multiple

.. csv-table:: 登録後の候補表
   :header: "候補 ID", "x1", "x2", "y1", "y2"

   0, 1, 0,   10, 15
   1, 1, 0.5, 12, 20
   2, 1, 1,   18, 9

ID 1 の測定値 12 と 20 はそのまま残ります。

**片方の物性値しか得られなかった場合** も、得られた値だけを登録できます。
例えば、ID 0 で ``y1`` が得られず、``y2`` が 10 だった場合は、``["", 10]`` とします。
上の例で ``values = [["", 10], [18, 9]]`` とすると、ID 0 の ``y1`` は空欄のまま、``y2`` に 10 が登録されます。
``""`` の代わりに ``None`` も使えます。

一部の物性列を選んで登録する方法は :doc:`objectives` を参照してください。

3. 再測定した値を上書きするか選ぶ
---------------------------------------------

ある試料で ``y1 = 10`` が登録済み、``y2`` は未測定とします。
今回の測定結果は ``y1 = 11`` 、``y2 = 15`` でした。
以前の値 10 を新しい値 11 に置き換えるかどうかを ``overwrite`` で選べます。

.. csv-table::
   :header: "設定", "登録後の y1", "登録後の y2", "動作"

   "``overwrite = True`` （既定）", 11, 15, "再測定した値に更新する"
   "``overwrite = False``", 10, 15, "空欄だけを埋める"

**再測定した値に更新する場合** は ``overwrite = True`` を指定します。省略しても同じ動作です。

.. literalinclude:: ../examples/register.py
   :language: python
   :start-after: # Repeat measurement
   :end-before: # Check replacement

**以前の値を残す場合** は ``overwrite = False`` を指定します。比較のため、同じ登録前の候補表から始めます。

.. literalinclude:: ../examples/register.py
   :language: python
   :start-after: # Fill empty cells
   :end-before: # Check preservation

どちらの設定でも、``None`` 、``""`` 、``np.nan`` を渡したセルは元の値を維持します。
例えば ``[[None, 15]]`` なら ``y1`` は変わりません。数値の 0 は測定値として登録されます。

.. _match-by-conditions:

4. 候補 ID が分からない場合
--------------------------------------

過去の実験結果など、実験条件と測定値だけが手元にある場合は、``nimo.insert_objectives`` を使います。
候補 ID の代わりに、実験条件が一致する行を探して測定値を登録します。

第 2 節の表と同じ結果が、提案とは逆の順番で記録されていたとします。
``results`` には候補表と同じ順に記述子をすべて並べ、その後ろに測定値を置きます。

.. literalinclude:: ../examples/register.py
   :language: python
   :start-after: # Match by conditions
   :end-before: # Check matching

``x1`` と ``x2`` の組で照合するので、結果の行順が違っても第 2 節と同じ候補表になります。
``insert_objectives`` でも ``overwrite`` の使い方は同じです。

入出力の指定
-------------------

* ``input_file`` は提案表または結果表、``output_file`` は **更新する既存の候補表** です。
  それぞれヘッダー付きのリストまたは CSV パスを指定できます。両者を混在させても構いません。
* 更新先がリストの場合、そのリスト自体を更新して同じリストを返します。元の表が必要な場合は先に ``copy.deepcopy`` で複製します。
  CSV の場合はファイルを更新して呼び出したクラスのインスタンスを返します。``selection`` と違い、更新先に ``None`` は使えません。
* ``num_objectives`` は候補表にある物性列の総数です。``objective_indices`` の順に値を渡します。
  列名による自動並べ替えは行いません。全物性を候補表の順に渡す場合は省略します。
* ``objective_values`` は原則として「実験数 × 登録物性数」の二次元リストです。
  1 物性の複数実験、または 1 実験の複数物性は一次元リストでも指定できます。

照合と登録の注意点
^^^^^^^^^^^^^^^^^^^^^^^^^

``output_update`` は候補 ID を使うため、提案から登録まで候補表の行順を変えないでください。

``insert_objectives`` は、数値誤差を考慮し、記述子を小数点以下5桁に丸めて照合します。
