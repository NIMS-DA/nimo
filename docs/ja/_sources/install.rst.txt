インストール
====================

インストール
--------------------

必要パッケージ
^^^^^^^^^^^^^^^^^^^^

* Python（サンプルの動作確認は 3.12）
* matplotlib
* numpy
* physbo >= 3.1.0
* scikit-learn
* scipy
* pyDOE3
* anthropic

.. _install_jp:

インストール手順
^^^^^^^^^^^^^^^^^^^^

PyPI から NIMO をインストールします。依存パッケージも同時にインストールされます。

.. code-block:: bash

   pip install nimo

``--user`` オプションを追加すると、ユーザーのホームディレクトリ以下にインストールされます。

.. code-block:: bash

   pip install --user nimo

アンインストール
--------------------

以下のコマンドを実行します。

.. code-block:: bash

   pip uninstall nimo
