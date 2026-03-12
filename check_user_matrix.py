import app

# make sure data is loaded and matrices built
ok = app.ensure_data()
print('ensure_data returned', ok)
print('app.df is', type(app.df))
if app.df is not None:
    print('df rows', len(app.df))

print('app.user_item_matrix is', type(app.user_item_matrix))
if app.user_item_matrix is not None:
    print('rows', app.user_item_matrix.shape)
    for uid in [1150086,530559]:
        print(uid, uid in app.user_item_matrix.index)
        if uid in app.user_item_matrix.index:
            v = app.user_item_matrix.loc[uid]
            count = (v>0).sum()
            print('nonzero count', count)
            # compute some recommendations
            interacted_items = v[v>0].index
            scores = app.item_similarity[interacted_items].sum(axis=1)
            scores = scores.drop(interacted_items, errors='ignore')
            print('scores size', scores.shape)
            print('top scores', scores.sort_values(ascending=False).head(5))

