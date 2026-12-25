NIMO ユーザーガイド
==============================

NIMO は材料探索の次の実験条件を提案する Python ライブラリです。
候補表を用意し、提案された条件で実験や計算を行い、結果を同じ表に戻して探索を続けます。

このガイドは NIMO |release| に対応しています。導入方法は :doc:`install` をご覧ください。

目的から探す
----------------

* **まず動かす** なら :doc:`basic_usage` で、ファイルを使わずに最初の提案と結果登録を試せます。
* **既存の実験結果を取り込む** 場合は :doc:`measurements` で、候補 ID と実験条件による照合を使い分けます。
* **候補表の一部の物性だけを使って探索する** 場合は :doc:`objectives` に進みます。
* **探索手法を選ぶ** には :doc:`ai_tools_manual` の目的別一覧をご覧ください。

.. toctree::
   :maxdepth: 1
   :caption: はじめに

   introduction
   install
   basic_usage

.. toctree::
   :maxdepth: 1
   :caption: 実験計画とデータ管理

   measurements
   objectives
   ai_tools_manual
   main_sample
   integration
   ivoryos

.. toctree::
   :maxdepth: 2
   :caption: リファレンス

   api
