はじめに
================

NIMO の役割
----------------

NIMO は、候補となる材料やプロセス条件と測定済みの物性値をもとに、次の実験を計画します。
物性値を最大化する、性質の異なる材料を探す、相境界を絞り込むなど、目的に応じて探索手法を選べます。
探索目的の異なるアルゴリズムを、``nimo.selection`` という一つのインターフェースで使える点が NIMO の特徴です。

もう一つの特徴は、**実験条件を離散的に列挙した候補表** を使って探索範囲を決められることです。
NIMO は原則として、この表の中から次の実験条件を選びます。
装置の動作範囲や原料の使用量などの制約を候補表の作成時に反映しておけば、
実施できない条件をあらかじめ提案の対象から除外できます。
具体例は :ref:`candidate-constraints` をご覧ください。

開発は `NIMS-OS <https://github.com/nimsos-dev/nimsos>`_ として始まりました。

.. image:: ../figures/modules.png
   :alt: 探索アルゴリズムと実験装置の組み合わせ例
   :align: center
   :width: 640px

実験計画と実験の実行
-----------------------------

1. **提案**　``nimo.selection`` が候補表を読み、実験条件を提案します。
2. **評価**　研究者、実験装置、またはシミュレーションがその条件で物性を評価します。
3. **登録**　``nimo.output_update`` または ``nimo.insert_objectives`` が測定値を候補表に書き込みます。

Python 内で完結する場合はリスト、装置や別のプログラムと連携する場合は CSV を使えます。
下図はロボット実験と組み合わせた例です。装置への指示や結果の回収は :doc:`integration` や :doc:`ivoryos` を参照してください。

.. image:: ../figures/cycle.png
   :alt: 実験計画、装置の操作、測定結果の反映を繰り返す例
   :align: center
   :width: 640px

実験計画を担う NIMO に加え、Model Context Protocol（MCP）を用いて複数の実験機器の動作をオーケストレーションする `NIMO Controller <https://github.com/NIMS-DA/nimo-controller>`_ も開発しています。

NIMOの引用
----------

NIMO を使用した際は、以下の文献を引用してください。

1. Ryo Tamura, Naruki Yoshikawa, Koji Tsuda, and Shoichi Matsuda,
   NIMO: a software platform for closed-loop materials exploration with diverse AI algorithms,
   *Digital Discovery* **5** (12), 5343–5355 (2026).
   `DOI: 10.1039/D6DD00371K <https://pubs.rsc.org/DD/article-lookup/doi/10.1039/D6DD00371K>`_.

2. Ryo Tamura, Koji Tsuda, and Shoichi Matsuda,
   NIMS-OS: An automation software to implement a closed loop between artificial intelligence and robotic experiments in materials science,
   *Science and Technology of Advanced Materials: Methods* **3** (1), 2232297 (2023).
   `DOI: 10.1080/27660400.2023.2232297 <https://www.tandfonline.com/doi/full/10.1080/27660400.2023.2232297>`_.

主な開発者
----------

- 田村 亮（物質・材料研究機構，東京大学）

- 松田 翔一（物質・材料研究機構）

- 津田 宏治（東京大学，物質・材料研究機構）

- 吉川 成輝（東京科学大学）

開発協力
----------

- 室賀 駿（産業技術総合研究所）

ライセンス
----------

本ソフトウェアのプログラムパッケージおよびソースコード一式はMIT Licenseに準じて配布しています．
