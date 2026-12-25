実行例とサンプルコード
=======================================

各例はインストール後に単独で実行できます。数値とラベルは説明用の模擬データです。

初期実験からベイズ最適化へ
-----------------------------------

30 通りの候補から RE で最初の 5 条件を選び、その後は PHYSBO で 2 条件ずつ提案します。
各サイクルで測定済みの最大値を表示し、最後に 9 条件の登録を確認します。
自分の実験に合わせるには ``evaluate`` を置き換え、提案順に結果を返します。

.. literalinclude:: ../examples/loop.py
   :language: python

:download:`loop.py <../examples/loop.py>`

二つの物性を使った無目的探索
----------------------------------

BLOX で物性空間を探索します。``values`` は提案 2 件に対して各 2 物性のリストです。

.. literalinclude:: ../examples/diversity.py
   :language: python

:download:`diversity.py <../examples/diversity.py>`

相ラベルを使った相図作成
---------------------------------

PDC に文字列のラベルを渡します。この例では温度 0 の 3 条件だけが未測定です。
数値ラベルを使って図を描く例は :doc:`basic_usage` のチュートリアルにあります。

.. literalinclude:: ../examples/phases.py
   :language: python

:download:`phases.py <../examples/phases.py>`

他の実行例
-----------------

* :download:`CSV を使った実験サイクル <../examples/csv_loop.py>` と :download:`candidates.csv <../examples/candidates.csv>`
* :download:`単目的・多目的の結果登録と再測定時の上書き <../examples/register.py>`
* :download:`5 物性のうち 2 物性を使った最適化と結果登録 <../examples/properties.py>`
* :download:`部分観測を利用した PTR <../examples/partial.py>`
