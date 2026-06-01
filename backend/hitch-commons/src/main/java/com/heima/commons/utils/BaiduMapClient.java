package com.heima.commons.utils;

import com.alibaba.fastjson.JSON;
import com.alibaba.fastjson.JSONArray;
import com.alibaba.fastjson.JSONObject;
import com.heima.commons.domin.bo.RoutePlanResultBO;

import java.util.HashMap;
import java.util.List;
import java.util.Map;

public class BaiduMapClient {
    private static final String API_URL = "https://api.map.baidu.com/routematrix/v2/driving";
    private static final String AK = System.getenv().getOrDefault("BAIDU_MAP_AK", "your-baidu-map-ak");


    public static List<RoutePlanResultBO> pathPlanning(String origins, String destinations) {
        Map<String, String> reqMap = new HashMap<>();
        reqMap.put("ak", AK);
        reqMap.put("origins", origins);
        reqMap.put("destinations", destinations);
        String result = null;
        try {
            result = HttpClientUtils.doGet(API_URL, reqMap);
        } catch (Exception e) {
            e.printStackTrace();
        }
        return resultAssemble(result);
    }

    public static List<RoutePlanResultBO> resultAssemble(String result) {
        List<RoutePlanResultBO> resultBOS = null;
        JSONObject jsonObject = (JSONObject) JSON.parse(result);
        if (null != jsonObject && jsonObject.getString("status").equals("0")) {
            JSONArray resultArray = jsonObject.getJSONArray("result");
            if (null != resultArray && !resultArray.isEmpty()) {
                resultBOS = resultArray.toJavaList(RoutePlanResultBO.class);
            }
        }
        return resultBOS;
    }

}
