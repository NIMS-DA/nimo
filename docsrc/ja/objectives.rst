探索に使う物性を選ぶ
===============================

候補表に多数の物性がある場合、その中から一部を選んで探索できます。
例えば、5 物性のうち 2 物性を使って最適化し、実験で得られた 5 物性すべてを同じ候補表に登録できます。

1. 複数物性のうち、指定した物性を対象とした探索を行う
----------------------------------------------------------

実験条件を ``x`` 、物性を ``y0`` 、``y1`` 、``y2`` 、``y3`` 、``y4`` とします。
ここでは PHYSBO を使って、**y0 と y3 をともに最大化する 2 目的最適化** を行います。

.. literalinclude:: ../examples/properties.py
   :language: python
   :end-before: # Record measurements

* ``num_objectives = 5`` は、候補表にある物性列の総数です。
* ``objective_indices = [0, 3]`` は、探索に使う物性の番号です。実験条件 ``x`` を除き、物性列の左から 0、1、2、3、4 と数えます。
* ``num_proposals = 1`` は、次に提案する実験条件の数です。

例えば ``x = 1`` の行は、``y0 = 12`` と ``y3 = 14`` が測定済みです。
ほかの 3 物性が空欄でも、この行は学習に使われます。``y1`` 、``y2`` 、``y4`` は実験条件にも目的関数にも使われません。

2. 実験結果を候補表に登録する
--------------------------------------------

``nimo.selection`` の ``objective_indices`` は **探索に使う物性** を指定します。
``nimo.output_update`` の ``objective_indices`` は **渡す測定値をどの列に書き込むか** を指定します。
探索対象が ``y0`` と ``y3`` でも、装置が 5 物性すべてを自動で測定した場合は、そのまま 5 物性を登録できます。

候補表の物性列は 5 列なので、どの場合も ``num_objectives = 5`` です。

.. list-table:: 測定結果の形式に合わせた登録方法
   :header-rows: 1

   * - 装置から得られた結果
     - 1 件分の測定値
     - 登録時の ``objective_indices``
   * - 5 物性すべて
     - ``[10, 15, 15, 20, 15]``
     - 省略
   * - 5 列のうち未測定の列は空欄
     - ``[10, "", "", 20, ""]``
     - 省略
   * - ``y0`` と ``y3`` の 2 列だけ
     - ``[10, 20]``
     - ``[0, 3]``

1 件の実験結果を登録する
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

第 1 節の提案に対して、測定結果の形式に合う例を一つ選んでください。

**① 5 物性すべてが自動で得られる場合**

候補表の列順 ``[y0, y1, y2, y3, y4]`` で 5 個の値を渡します。探索対象外の 3 物性も記録されます。

.. literalinclude:: ../examples/all_properties.py
   :language: python
   :end-before: # Check all five properties

**② 未測定の列が空欄の場合**

``y0 = 10`` と ``y3 = 20`` だけが得られた場合も、5 列分のリストをそのまま渡せます。
``""`` または ``None`` の位置は更新されず、すでに値があればそのまま残ります。

.. literalinclude:: ../examples/properties.py
   :language: python
   :start-after: # Record measurements
   :end-before: # Check the proposed row

**③ y0 と y3 の 2 列だけが得られる場合**

``objective_indices = [0, 3]`` を指定すると、1 番目の値が ``y0`` に、2 番目の値が ``y3`` に登録されます。
② と ③ で更新される列と値は同じです。

.. code-block:: python

   values = [10, 20]

   nimo.output_update(input_file = proposals,
                      output_file = candidates,
                      num_objectives = 5,
                      objective_indices = [0, 3],
                      objective_values = values)

2 件の実験結果をまとめて登録する
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

次に、``num_proposals = 2`` として実験条件を 2 件提案します。

.. literalinclude:: ../examples/properties.py
   :language: python
   :start-after: # Request two experiments
   :end-before: # Record two experiments

**実験 1 件につき一つのリストを作り、提案された順に並べます。**
1 件目は ``y0 = 10`` 、``y3 = 20`` 、2 件目は ``y0 = 15`` 、``y3 = 30`` だったとします。
ここでも、次の三つの例から一つを選んでください。

**① 5 物性すべてが自動で得られる場合**

.. code-block:: python

   values = [[10, 15, 15, 20, 15],
             [15, 12, 18, 30, 16]]

   nimo.output_update(input_file = proposals,
                      output_file = candidates,
                      num_objectives = 5,
                      objective_values = values)

**② 未測定の列が空欄の場合**

.. literalinclude:: ../examples/properties.py
   :language: python
   :start-after: # Record two experiments
   :end-before: # Check both rows

**③ y0 と y3 の 2 列だけが得られる場合**

.. code-block:: python

   values = [[10, 20],
             [15, 30]]

   nimo.output_update(input_file = proposals,
                      output_file = candidates,
                      num_objectives = 5,
                      objective_indices = [0, 3],
                      objective_values = values)

どの形式で登録しても、次回の ``nimo.selection`` で ``objective_indices = [0, 3]`` を指定すれば、
``y0`` と ``y3`` だけを使って 2 目的最適化を続けられます。``[3]`` に変更すると、``y3`` だけを使う単目的探索になります。

:download:`properties.py <../examples/properties.py>` では、② の形式で 1 件の提案と登録、続いて 2 件の提案と登録を実行できます。
再測定時の上書きについては :doc:`measurements` を参照してください。

3. 探索に使う物性の一部が測定できなかった場合
----------------------------------------------------------------

``y0`` と ``y3`` を対象に探索しているとき、片方の値しか得られていない状態を **部分観測** と呼びます。
対象外の 3 物性に空欄があっても、``y0`` と ``y3`` がそろっていれば部分観測にはなりません。

.. csv-table:: 測定結果と次回の PHYSBO の動作（既定の設定）
   :header: "y0", "y1", "y2", "y3", "y4", "学習に使うか", "提案対象になるか"

   10, "", "", 20, "", はい, いいえ
   10, "", "", "", "", いいえ, はい
   "", "", "", "", "", いいえ, はい

例えば 2 行目のように ``y0`` だけが得られた場合、次回の ``nimo.selection`` で次の二つを設定できます。

* **同じ条件を再び提案してよいか** — ``repropose_partial = True`` （既定）なら再提案の対象になります。
  ``False`` にすると、``y0`` と ``y3`` が両方とも未測定の候補だけが提案対象になります。
* **得られた値だけでも学習に使うか** — 既定の ``partial_observations = False`` では、両方の値がそろった行で学習します。
  BLOX と PTR では ``True`` にすると、``y0`` だけが得られた行も ``y0`` の学習に使えます。PHYSBO と BOMP の多目的探索では ``True`` は指定できません。

PTR で測定済みの値を学習に使う例
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``x = 4`` で ``y0 = 10`` だけが得られたとします。
次の例では、この値を ``y0`` の学習に使い、次の実験条件は ``x = 5`` と ``x = 6`` のどちらかから選びます。
``ptr_ranges`` は ``y0`` と ``y3`` の順に目標範囲を指定します。

.. literalinclude:: ../examples/partial.py
   :language: python
   :end-before: assert batch

再提案されるのは実験条件です。どの物性を測定するかは実験側で決めます。
